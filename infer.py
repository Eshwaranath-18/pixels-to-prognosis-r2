"""DAY 3 / final step: tune post-processing on the validation split, then predict the test set and build predictions.zip.

Tune:    python infer.py tune --prep PREP --run RUN
Predict: python infer.py predict --test_dir /kaggle/input/.../test_inputs --ids /kaggle/input/.../test_case_ids.csv --run RUN --out /kaggle/working/predictions

Post-processing (all explained in the report):
 1. enforce nesting ET inside TC inside WT
 2. drop whole-tumour islands smaller than comp_min voxels (cuts false-positive volume and HD95)
 3. if the enhancing tumour has fewer than et_min voxels, relabel it as necrotic core
    (a tiny false ET in a case with no ET scores 0 for ET; a tiny correct ET is worth little anyway)
The two numbers are chosen on the validation split by a proxy score 20*WT + 20*TC + 25*ET (mean Dice)."""
import argparse
import csv
import json
import os
import time
import zipfile

import nibabel as nib
import numpy as np
import torch
from monai.inferers import sliding_window_inference
from monai.networks.nets import SegResNet
from scipy import ndimage as ndi

from common import MODS, dice, find_cases, load_nii, preprocess, regions, to_labels

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["tune", "predict"])
ap.add_argument("--run", required=True)
ap.add_argument("--weights", default=None, help="default: <run>/final.pt")
ap.add_argument("--prep", default=None)
ap.add_argument("--test_dir", default=None)
ap.add_argument("--ids", default=None)
ap.add_argument("--out", default="predictions")
ap.add_argument("--patch", type=int, default=128)
ap.add_argument("--filters", type=int, default=16)
ap.add_argument("--no_tta", action="store_true")
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = SegResNet(spatial_dims=3, init_filters=a.filters, in_channels=4, out_channels=3, dropout_prob=0.2,
                  blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1)).to(dev)
model.load_state_dict(torch.load(a.weights or f"{a.run}/final.pt", map_location=dev))
model.eval()


@torch.no_grad()
def predict(x):
    """x: (4,H,W,D) array -> bool (3,H,W,D) [TC, WT, ET]; flip test-time augmentation unless --no_tta."""
    xt = torch.from_numpy(np.asarray(x, dtype=np.float32))[None].to(dev)

    def run(t):
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            return torch.sigmoid(sliding_window_inference(t, (a.patch,) * 3, 2, model, overlap=0.5, mode="gaussian").float())
    p = run(xt)
    if not a.no_tta:
        p = (p + run(xt.flip(2)).flip(2)) / 2
    return (p[0] > 0.5).cpu().numpy()


def postprocess(pred, et_min, comp_min, lab=None):
    tc, wt, et = pred[0].copy(), pred[1].copy(), pred[2].copy()
    tc |= et; wt |= tc  # nesting
    if comp_min > 0 and wt.any():
        if lab is None:
            lab = ndi.label(wt, structure=np.ones((3, 3, 3)))[0]
        keep = np.bincount(lab.ravel()) >= comp_min; keep[0] = False
        k = keep[lab]; wt &= k; tc &= k; et &= k
    if et.sum() < et_min:
        et[:] = False
    return np.stack([tc, wt, et])


if a.mode == "tune":
    ids = json.load(open(f"{a.run}/split.json"))["val"]
    preds, gts, labs = [], [], []
    for cid in ids:
        pr = predict(np.load(f"{a.prep}/img/{cid}.npy"))
        pr[0] |= pr[2]; pr[1] |= pr[0]
        preds.append(pr); gts.append(regions(np.load(f"{a.prep}/seg/{cid}.npy")))
        labs.append(ndi.label(pr[1], structure=np.ones((3, 3, 3)))[0])
    best, rows = None, []
    for et_min in (0, 30, 100, 300, 800):
        for comp_min in (0, 100, 500, 2000):
            d = np.array([[dice(q[k], g[k]) for k in range(3)]
                          for q, g in ((postprocess(p, et_min, comp_min, l), g) for p, g, l in zip(preds, gts, labs))]).mean(0)
            score = 20 * d[1] + 20 * d[0] + 25 * d[2]
            rows.append([et_min, comp_min, *d.round(4), round(score, 3)])
            if best is None or score > best[0]:
                best = (score, et_min, comp_min)
            print(f"et_min {et_min:4d} comp_min {comp_min:5d} | TC {d[0]:.4f} WT {d[1]:.4f} ET {d[2]:.4f} | proxy {score:.2f}/65", flush=True)
    json.dump({"et_min": best[1], "comp_min": best[2], "proxy_score": best[0]}, open(f"{a.run}/postproc.json", "w"))
    with open(f"{a.run}/postproc_sweep.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["et_min", "comp_min", "dice_TC", "dice_WT", "dice_ET", "proxy"]); w.writerows(rows)
    print("best:", best)
else:
    pp = json.load(open(f"{a.run}/postproc.json")) if os.path.exists(f"{a.run}/postproc.json") else {"et_min": 50, "comp_min": 100}
    print("post-processing:", pp)
    cases = find_cases(a.test_dir)
    ids = [r[0].strip() for r in csv.reader(open(a.ids)) if r and r[0].strip()]
    if ids and ids[0] not in cases and not ids[0].startswith("R2"):
        ids = ids[1:]  # header row
    missing = [i for i in ids if i not in cases]
    assert not missing, f"{len(missing)} ids from the csv have no scans, e.g. {missing[:3]}"
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    for n, cid in enumerate(ids):
        paths = cases[cid]
        ref = next((m for m in MODS if os.path.getsize(paths[m]) > 0), None)  # any readable scan gives header/affine
        try:
            if any(os.path.getsize(paths[m]) == 0 for m in MODS):
                raise ValueError("empty input file")
            nii = nib.load(paths["t1"])
            img = np.stack([load_nii(paths[m])[0] for m in MODS])
            x, bbox = preprocess(img)
            pred = postprocess(predict(x), pp["et_min"], pp["comp_min"])
            full = np.zeros(img.shape[1:], np.uint8)
            full[tuple(slice(lo, hi) for lo, hi in bbox)] = to_labels(pred)
        except Exception as e:  # unreadable input: write an all-background mask so the zip stays complete
            print(f"WARNING {cid}: {e} -> writing empty mask")
            nii = nib.load(paths[ref]) if ref else nib.Nifti1Image(np.zeros((240, 240, 155), np.int16), np.eye(4))
            full = np.zeros((240, 240, 155), np.uint8)
        hdr = nii.header.copy(); hdr.set_data_dtype(np.uint8)
        nib.save(nib.Nifti1Image(full, nii.affine, hdr), f"{a.out}/{cid}.nii.gz")
        if n % 10 == 0:
            print(f"{n + 1}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    zpath = f"{a.out.rstrip('/')}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for cid in ids:
            z.write(f"{a.out}/{cid}.nii.gz", arcname=f"{cid}.nii.gz")
    # verify the zip the way the organisers will read it
    with zipfile.ZipFile(zpath) as z:
        names = sorted(z.namelist())
    assert names == sorted(f"{i}.nii.gz" for i in ids), "zip contents do not match the id list"
    for cid in ids:
        m = np.asarray(nib.load(f"{a.out}/{cid}.nii.gz").dataobj)
        assert m.shape == (240, 240, 155) and set(np.unique(m)) <= {0, 1, 2, 3}, cid
    print(f"OK: {zpath} has {len(ids)} valid masks. Inference took {(time.time() - t0) / 60:.1f} min on {'GPU' if dev == 'cuda' else 'CPU'}.")
