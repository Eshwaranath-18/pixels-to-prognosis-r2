"""DAY 2: train a 3D SegResNet from scratch inside a fixed GPU-time budget.

Fresh run:   python train.py --prep /kaggle/working/prep --out /kaggle/working/run --budget_hours 6.5 --session_hours 3.25
Next session: add --resume_from /kaggle/input/<previous-notebook>/run/last.pt
Quick test:  python train.py --prep ... --out ... --budget_hours 0.1   (about 6 minutes)

Design choices (explain these in the writeup):
- Region-based targets: 3 sigmoid outputs (TC, WT, ET) instead of 4-class softmax, matching how we are scored.
- Dice + BCE loss: Dice handles class imbalance, BCE gives stable gradients.
- Patch sampling oversamples enhancing tumour (40%) and tumour (30%), random location (30%).
- LR follows a cosine curve over *wall-clock time*, so the run ends exactly at the budget.
- Elapsed time (incl. validation) is stored in checkpoints so the budget is counted across sessions.
"""
import argparse
import csv
import json
import math
import os
import random
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from monai.inferers import sliding_window_inference
from monai.losses import DiceLoss
from monai.networks.nets import SegResNet
from torch.utils.data import DataLoader, Dataset

from common import dice, hd95, regions

p = argparse.ArgumentParser()
p.add_argument("--prep", required=True)
p.add_argument("--out", required=True)
p.add_argument("--budget_hours", type=float, default=6.5)
p.add_argument("--session_hours", type=float, default=3.25)
p.add_argument("--resume_from", default=None)
p.add_argument("--init_weights", default=None, help="start from these weights (model state_dict) with a fresh optimiser and clock")
p.add_argument("--seed", type=int, default=42)
p.add_argument("--patch", type=int, default=128)
p.add_argument("--bs", type=int, default=2)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--filters", type=int, default=16)
p.add_argument("--workers", type=int, default=3)
p.add_argument("--val_every_min", type=float, default=20)
a = p.parse_args()

os.makedirs(a.out, exist_ok=True)
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = dev == "cuda"
gpu_name = torch.cuda.get_device_name(0) if dev == "cuda" else "CPU"

# ---------------- split (fixed by seed, saved so inference/report use the same one) ----------------
ids = sorted(f[:-4] for f in os.listdir(f"{a.prep}/img"))
rnd = random.Random(a.seed); rnd.shuffle(ids)
nval = max(2, int(0.15 * len(ids)))
val_ids, train_ids = ids[:nval], ids[nval:]
if os.environ.get("OLD_SPLIT"):  # keep the original validation cases; every other case (incl. newly recovered ones) trains
    _old = json.load(open(os.environ["OLD_SPLIT"]))
    val_ids = [i for i in _old["val"] if i in ids]; _v = set(val_ids)
    train_ids = [i for i in ids if i not in _v]
json.dump({"train": train_ids, "val": val_ids}, open(f"{a.out}/split.json", "w"))
json.dump(vars(a) | {"gpu": gpu_name}, open(f"{a.out}/config.json", "w"), indent=1)
print(f"{len(train_ids)} train / {len(val_ids)} val cases, device={gpu_name}")


# ---------------- data ----------------
class PatchDS(Dataset):
    def __init__(self, root, ids, patch, seed):
        self.root, self.ids, self.P, self.seed, self.offset = root, ids, patch, seed, 0

    def __len__(self):
        return 10 ** 9

    def __getitem__(self, i):
        i += self.offset
        rng = np.random.default_rng(self.seed * 1_000_003 + i)
        cid = self.ids[rng.integers(len(self.ids))]
        img = np.load(f"{self.root}/img/{cid}.npy", mmap_mode="r")
        seg = np.load(f"{self.root}/seg/{cid}.npy")
        P, shp, r = self.P, seg.shape, rng.random()
        if r < 0.4 and (seg == 3).any():
            idx = np.argwhere(seg == 3)
        elif r < 0.7 and (seg > 0).any():
            idx = np.argwhere(seg > 0)
        else:
            idx = None
        c = idx[rng.integers(len(idx))] if idx is not None else np.array([rng.integers(s) for s in shp])
        start = [int(np.clip(ci - P // 2, 0, max(s - P, 0))) for ci, s in zip(c, shp)]
        sl = tuple(slice(st, st + P) for st in start)
        x = np.asarray(img[(slice(None),) + sl], dtype=np.float32)
        y = seg[sl]
        if any(s < P for s in y.shape):  # tiny volumes: pad to patch size
            pad = [(0, P - s) for s in y.shape]
            x, y = np.pad(x, [(0, 0)] + pad), np.pad(y, pad)
        return torch.from_numpy(x), torch.from_numpy(y.astype(np.int64))


def make_targets(y):  # y: (B,H,W,D) labels -> (B,3,H,W,D) float [TC, WT, ET]
    return torch.stack([(y == 1) | (y == 3), y > 0, y == 3], 1).float()


def gpu_aug(x, y):
    """Augmentation on the GPU (CPU cores are the bottleneck on Kaggle)."""
    B = x.shape[0]
    for b in range(B):
        for ax in (1, 2, 3):
            if random.random() < 0.5:
                x[b] = x[b].flip(ax); y[b] = y[b].flip(ax - 1)
        if random.random() < 0.5 and x.shape[2] == x.shape[3]:  # swap two in-plane axes
            x[b] = x[b].transpose(2, 3).clone(); y[b] = y[b].transpose(1, 2).clone()
    scale = 1 + (torch.rand(B, 4, 1, 1, 1, device=x.device) - 0.5) * 0.3
    shift = (torch.rand(B, 4, 1, 1, 1, device=x.device) - 0.5) * 0.2
    x = x * scale + shift
    noisy = (torch.rand(B, 1, 1, 1, 1, device=x.device) < 0.3).float()
    x = x + noisy * torch.randn_like(x) * 0.05
    drop = torch.rand(B, 4, 1, 1, 1, device=x.device) < 0.04  # random missing modality -> robustness
    return x.masked_fill(drop, 0.0), y


# ---------------- model / loss / optimiser ----------------
model = SegResNet(spatial_dims=3, init_filters=a.filters, in_channels=4, out_channels=3,
                  dropout_prob=0.2, blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1)).to(dev)
print(f"parameters: {sum(q.numel() for q in model.parameters()) / 1e6:.2f} M (all random init)")
dice_loss = DiceLoss(smooth_nr=0, smooth_dr=1e-5, squared_pred=True, sigmoid=True)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

step, elapsed0, best, sess_id = 0, 0.0, -1.0, 1
if a.init_weights:
    model.load_state_dict(torch.load(a.init_weights, map_location=dev)); print("initialised from", a.init_weights, flush=True)
if a.resume_from:
    ck = torch.load(a.resume_from, map_location=dev)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
    step, elapsed0, best, sess_id = ck["step"], ck["elapsed"], ck["best"], ck["session"] + 1
    print(f"resumed: step {step}, {elapsed0 / 3600:.2f} h already used, starting session {sess_id}")

ds = PatchDS(a.prep, train_ids, a.patch, a.seed); ds.offset = step * a.bs
loader = iter(DataLoader(ds, batch_size=a.bs, num_workers=a.workers, pin_memory=dev == "cuda",
                         persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None))


@torch.no_grad()
def predict(x):  # x: float16 numpy (4,H,W,D) -> bool (3,H,W,D)
    xt = torch.from_numpy(np.asarray(x, dtype=np.float32))[None].to(dev)
    with torch.autocast(dev, dtype=torch.float16, enabled=use_amp):
        lo = sliding_window_inference(xt, (a.patch,) * 3, 2, model, overlap=0.5, mode="gaussian")
    return (torch.sigmoid(lo.float())[0] > 0.5).cpu().numpy()


def validate(case_ids, with_hd=False):
    model.eval(); rows = []
    for cid in case_ids:
        pred = predict(np.load(f"{a.prep}/img/{cid}.npy"))
        gt = regions(np.load(f"{a.prep}/seg/{cid}.npy"))
        row = {"case": cid}
        for k, name in enumerate(["TC", "WT", "ET"]):
            row[f"dice_{name}"] = dice(pred[k], gt[k])
            if with_hd:
                row[f"hd95_{name}"] = hd95(pred[k], gt[k])
        rows.append(row)
    model.train()
    return rows


def save_ck(path):
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                "step": step, "elapsed": elapsed(), "best": best, "session": sess_id}, path)


# ---------------- training loop ----------------
log_path = f"{a.out}/train_log.csv"
new_log = not os.path.exists(log_path)
logf = open(log_path, "a", newline=""); logw = csv.writer(logf)
if new_log:
    logw.writerow(["timestamp", "session", "step", "elapsed_h", "lr", "train_loss", "val_dice_TC", "val_dice_WT", "val_dice_ET", "val_mean"])
t_sess, sess_start = time.time(), datetime.now().isoformat(timespec="seconds")
elapsed = lambda: elapsed0 + time.time() - t_sess
budget_s, last_val, last_ck, run_loss, run_n = a.budget_hours * 3600, time.time(), time.time(), 0.0, 0
model.train()
finished = False
while True:
    el = elapsed()
    if el >= budget_s:
        finished = True; break
    if time.time() - t_sess >= a.session_hours * 3600:
        break
    lr = max(a.lr * min(1.0, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * el / budget_s)), 1e-6)
    for g in opt.param_groups:
        g["lr"] = lr
    x, y = next(loader)
    x, y = gpu_aug(x.to(dev, non_blocking=True), y.to(dev, non_blocking=True))
    t = make_targets(y)
    with torch.autocast(dev, dtype=torch.float16, enabled=use_amp):
        logits = model(x)
    logits = logits.float()
    loss = dice_loss(logits, t) + F.binary_cross_entropy_with_logits(logits, t)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
    scaler.step(opt); scaler.update()
    step += 1; run_loss += loss.item(); run_n += 1

    if time.time() - last_val > a.val_every_min * 60:
        rows = validate(val_ids[:8])
        d = [float(np.mean([r[f"dice_{n}"] for r in rows])) for n in ("TC", "WT", "ET")]
        m = float(np.mean(d))
        logw.writerow([datetime.now().isoformat(timespec="seconds"), sess_id, step, f"{elapsed() / 3600:.3f}", f"{lr:.2e}",
                       f"{run_loss / max(run_n, 1):.4f}", *[f"{v:.4f}" for v in d], f"{m:.4f}"]); logf.flush()
        print(f"step {step} | {elapsed() / 3600:.2f} h | loss {run_loss / max(run_n, 1):.3f} | val dice TC {d[0]:.3f} WT {d[1]:.3f} ET {d[2]:.3f}")
        if m > best:
            best = m; torch.save(model.state_dict(), f"{a.out}/best.pt")
        run_loss, run_n, last_val = 0.0, 0, time.time()
    elif step % 100 == 0:
        print(f"step {step} | {elapsed() / 3600:.2f} h | loss {run_loss / max(run_n, 1):.3f} | lr {lr:.2e}", flush=True)
    if time.time() - last_ck > 600:
        save_ck(f"{a.out}/last.pt"); last_ck = time.time()

# ---------------- end of session ----------------
save_ck(f"{a.out}/last.pt")
sess_path = f"{a.out}/sessions.csv"
new = not os.path.exists(sess_path)
with open(sess_path, "a", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["session", "start", "end", "duration_h", "gpu", "gpus_used", "steps_at_end"])
    w.writerow([sess_id, sess_start, datetime.now().isoformat(timespec="seconds"),
                f"{(time.time() - t_sess) / 3600:.3f}", gpu_name, 1, step])
print(f"session {sess_id} over: total {elapsed() / 3600:.2f} h of {a.budget_hours} h used")

if finished:
    torch.save(model.state_dict(), f"{a.out}/final.pt")
    rows = validate(val_ids, with_hd=True)
    with open(f"{a.out}/val_per_case.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    for n in ("TC", "WT", "ET"):
        hd = [r[f"hd95_{n}"] for r in rows if np.isfinite(r[f"hd95_{n}"])]
        print(f"FINAL {n}: dice {np.mean([r[f'dice_{n}'] for r in rows]):.4f} | hd95 {np.mean(hd):.2f} mm "
              f"({len(rows) - len(hd)} cases with one-sided empty region)")
