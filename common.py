"""Shared helpers: finding cases, preprocessing, region masks, metrics."""
import glob
import os
import re

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

MODS = ["t1", "t1c", "t2", "flair"]
ALIAS = {"t1n": "t1", "t2w": "t2", "t2f": "flair", "t1ce": "t1c", "t1gd": "t1c", "t1post": "t1c"}


def _strip_ext(name):
    for e in (".nii.gz", ".nii"):
        if name.lower().endswith(e):
            return name[: -len(e)]
    return name


def find_cases(root):
    """Group NIfTI files into cases. Returns {case_id: {mod: path, 'seg': path?}} for cases having all 4 modalities.

    Layout handled: one folder per case (case id = folder name). Some folders hold a 0-byte file for a modality
    AND a real file for that modality under another source name (e.g. 00000423_brain_t1.nii next to an empty
    R2-0084_t1n.nii). For each modality we prefer a non-empty file, and among those the one named after the case.
    If a folder does not contain files named after itself (flat layouts), files are grouped by name prefix instead."""
    bydir = {}
    for p in glob.glob(os.path.join(root, "**", "*.nii*"), recursive=True):
        if not os.path.isfile(p):
            continue
        par = os.path.dirname(p)
        np_ = par if _strip_ext(os.path.basename(par)) != os.path.basename(par) else p  # folder named like a .nii file
        stem = _strip_ext(os.path.basename(np_))
        parts = re.split(r"[_\-]", stem)
        last = parts[-1].lower()
        tok = ALIAS.get(last, last)
        if tok not in MODS + ["seg"]:
            continue
        base = stem[: len(stem) - len(parts[-1]) - 1] if len(parts) > 1 else os.path.basename(os.path.dirname(np_))
        bydir.setdefault(os.path.dirname(np_), []).append((tok, base, p))
    out = {}
    for d, items in bydir.items():
        dname = os.path.basename(d)
        bases = {b for _, b, _ in items}
        groups = {dname: items} if dname in bases else {b: [t for t in items if t[1] == b] for b in bases}
        for cid, its in groups.items():
            ranked = sorted(its, key=lambda t: (os.path.getsize(t[2]) == 0, t[1] != cid, t[2]))
            paths = {}
            for tok, _, p in ranked:
                paths.setdefault(tok, p)
            if all(m in paths for m in MODS):
                out[cid] = paths
    return dict(sorted(out.items()))


def load_nii(path):
    img = nib.load(path)
    return img.get_fdata(dtype=np.float32), img.affine


def preprocess(img4, margin=2):
    """img4: (4,H,W,D) float32 raw. Returns normalised cropped array and bbox [[lo,hi],...].
    - crop to brain bounding box (non-zero voxels)
    - per-modality: clip to 0.5-99.5 percentile of brain voxels, then z-score on brain voxels
    - background stays exactly 0"""
    mask = (img4 != 0).any(0)
    if mask.any():
        idx = np.where(mask)
        bbox = [[max(int(i.min()) - margin, 0), min(int(i.max()) + 1 + margin, s)]
                for i, s in zip(idx, mask.shape)]
    else:
        bbox = [[0, s] for s in mask.shape]
    sl = tuple(slice(lo, hi) for lo, hi in bbox)
    crop = img4[(slice(None),) + sl]
    out = np.zeros_like(crop)
    for c in range(crop.shape[0]):
        v = crop[c]
        m = v != 0
        if m.sum() > 10:
            lo, hi = np.percentile(v[m], (0.5, 99.5))
            vv = np.clip(v[m], lo, hi)
            out[c][m] = (vv - vv.mean()) / (vv.std() + 1e-8)
    return out, bbox


def regions(seg):
    """label map -> bool array (3,...) in order TC, WT, ET."""
    return np.stack([(seg == 1) | (seg == 3), seg > 0, seg == 3])


def to_labels(pred):
    """bool (3,...) [TC, WT, ET] -> uint8 label map (0,1,2,3)."""
    out = np.zeros(pred.shape[1:], np.uint8)
    out[pred[1]] = 2
    out[pred[0]] = 1
    out[pred[2]] = 3
    return out


def dice(p, g):
    """Dice with the competition's empty-region rule."""
    ps, gs = p.sum(), g.sum()
    if ps == 0 and gs == 0:
        return 1.0
    if ps == 0 or gs == 0:
        return 0.0
    return float(2.0 * (p & g).sum() / (ps + gs))


def hd95(p, g, spacing=(1.0, 1.0, 1.0)):
    """95th percentile Hausdorff distance in mm. Empty/empty -> 0 (perfect); one empty -> inf."""
    if not p.any() and not g.any():
        return 0.0
    if not p.any() or not g.any():
        return float("inf")
    sp = p & ~ndi.binary_erosion(p)
    sg = g & ~ndi.binary_erosion(g)
    dg = ndi.distance_transform_edt(~sg, sampling=spacing)
    dp = ndi.distance_transform_edt(~sp, sampling=spacing)
    d = np.concatenate([dg[sp], dp[sg]])
    return float(np.percentile(d, 95))
