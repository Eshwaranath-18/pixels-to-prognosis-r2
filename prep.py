"""DAY 1: preprocess every labelled training case once and cache it as .npy (4 CPU processes).
Usage: python prep.py <train_folder> <output_folder> [--limit N] [--workers 4]
Output: <out>/img/<id>.npy (float16, 4xHxWxD cropped+normalised), <out>/seg/<id>.npy (uint8), <out>/meta.json
No learned model is used, so this does not count toward the 9 GPU-hour budget."""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from common import MODS, find_cases, load_nii, preprocess

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("out")
ap.add_argument("--limit", type=int, default=0, help="only first N cases (for quick tests)")
ap.add_argument("--workers", type=int, default=4)
a = ap.parse_args()
os.makedirs(f"{a.out}/img", exist_ok=True)
os.makedirs(f"{a.out}/seg", exist_ok=True)


def work(item):
    """Returns (case_id, meta, error). A broken case (empty/corrupt file) is skipped, not fatal."""
    cid, paths = item
    try:
        for pth in paths.values():
            if os.path.getsize(pth) == 0:
                raise ValueError("empty file " + os.path.basename(pth))
        img = np.stack([load_nii(paths[m])[0] for m in MODS])
        seg = np.rint(load_nii(paths["seg"])[0]).astype(np.uint8)
        seg[seg == 4] = 3  # in case ET is stored as 4
        assert img.shape[1:] == seg.shape, (cid, img.shape, seg.shape)
        x, bbox = preprocess(img)
        sl = tuple(slice(lo, hi) for lo, hi in bbox)
        np.save(f"{a.out}/img/{cid}.npy", x.astype(np.float16))
        np.save(f"{a.out}/seg/{cid}.npy", seg[sl])
        return cid, {"orig_shape": list(seg.shape), "bbox": bbox, "voxels_per_label": [int((seg == k).sum()) for k in range(4)]}, None
    except Exception as e:
        return cid, None, f"{type(e).__name__}: {e}"


if __name__ == "__main__":
    cases = find_cases(a.data)
    train = {k: v for k, v in cases.items() if "seg" in v}
    print(f"found {len(cases)} cases with 4 modalities, {len(train)} with a label")
    if not train:
        print("No labelled cases found. First 15 files I can see:")
        print(os.popen(f"find '{a.data}' -name '*.nii*' | head -15").read())
        sys.exit("Check how files are named, then edit find_cases() / ALIAS in common.py")
    items = list(train.items())[: a.limit or None]
    t0, meta, skipped = time.time(), {}, {}
    with Pool(a.workers) as pool:
        for n, (cid, m, err) in enumerate(pool.imap_unordered(work, items)):
            if err:
                skipped[cid] = err
            else:
                meta[cid] = m
            if n % 20 == 0:
                print(f"{n + 1}/{len(items)}  {time.time() - t0:.0f}s  (skipped so far: {len(skipped)})", flush=True)
    json.dump(meta, open(f"{a.out}/meta.json", "w"))
    json.dump(skipped, open(f"{a.out}/skipped.json", "w"), indent=1)
    print(f"SKIPPED {len(skipped)} broken cases, e.g.:", dict(list(skipped.items())[:5]))
    if not meta:
        sys.exit("No usable cases at all.")
    no_et = sum(m["voxels_per_label"][3] == 0 for m in meta.values())
    print(f"done in {time.time() - t0:.0f}s. Cases with NO enhancing tumour: {no_et}/{len(meta)}")
