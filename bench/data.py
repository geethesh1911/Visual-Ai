"""Public anomaly datasets -> one benchmark manifest.

Supported (download them yourself; see bench/README.md):
  visa    VisA (CC BY 4.0)            root contains split_csv/1cls.csv
  mvtec2  MVTec AD 2 (CC BY-NC-SA 4.0) root contains <category>/train/good, <category>/test_public
  mvtec   MVTec AD (CC BY-NC-SA 4.0)   root contains <category>/train/good, <category>/test, <category>/ground_truth
  mpdd    MPDD metal parts (CC BY-NC-SA 4.0), same layout as mvtec

Reference boxes come from the pixel masks: each connected defect region becomes
one box. Nearby fragments of the same defect (gap < 1% of the image side) are
joined first, and specks smaller than MIN_FRAC of the image are dropped.
"""
import csv
import random
from pathlib import Path

import cv2
import numpy as np

MIN_FRAC = 1e-4  # drop mask components below 0.01% of image area
JOIN_FRAC = 0.01  # join fragments closer than 1% of the shorter side


def mask_to_boxes(mask):
    """Binary mask (H,W) -> list of normalized [x0,y0,x1,y1]."""
    h, w = mask.shape
    m = (mask > 0).astype(np.uint8)
    if m.sum() == 0:
        return []
    k = max(1, int(round(JOIN_FRAC * min(h, w))))
    joined = cv2.dilate(m, np.ones((k, k), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    boxes = []
    for i in range(1, n):
        comp = (lab == i) & (m > 0)  # original pixels of this joined region
        if comp.sum() < MIN_FRAC * h * w:
            continue
        ys, xs = np.nonzero(comp)
        boxes.append([xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h])
    return boxes


def read_mask(path, shape=None):
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    if shape is not None and m.shape != shape:
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return m


def _visa(root):
    root = Path(root)
    rows = list(csv.DictReader(open(root / "split_csv" / "1cls.csv")))
    out = []
    for r in rows:
        out.append(dict(category=r["object"], split=r["split"],
                        label=r["label"], image=str(root / r["image"]),
                        mask=str(root / r["mask"]) if r.get("mask") else None))
    return out


def _mvtec2(root):
    root = Path(root)
    out = []
    for cat in sorted(p for p in root.iterdir() if p.is_dir()):
        for p in sorted((cat / "train" / "good").glob("*.png")):
            out.append(dict(category=cat.name, split="train", label="normal", image=str(p), mask=None))
        tp = cat / "test_public"
        for p in sorted((tp / "good").glob("*.png")):
            out.append(dict(category=cat.name, split="test", label="normal", image=str(p), mask=None))
        for p in sorted((tp / "bad").glob("*.png")):
            m = tp / "ground_truth" / "bad" / (p.stem + "_mask.png")
            out.append(dict(category=cat.name, split="test", label="anomaly", image=str(p),
                            mask=str(m) if m.exists() else None))
    return out


def _mvtec(root):
    root = Path(root)
    out = []
    for cat in sorted(p for p in root.iterdir() if (p / "train").is_dir()):
        for p in sorted((cat / "train" / "good").glob("*.png")):
            out.append(dict(category=cat.name, split="train", label="normal", image=str(p), mask=None))
        for d in sorted((cat / "test").iterdir()):
            for p in sorted(d.glob("*.png")):
                if d.name == "good":
                    out.append(dict(category=cat.name, split="test", label="normal", image=str(p), mask=None))
                else:
                    m = cat / "ground_truth" / d.name / (p.stem + "_mask.png")
                    out.append(dict(category=cat.name, split="test", label="anomaly", image=str(p),
                                    mask=str(m) if m.exists() else None, defect=d.name))
    return out


LOADERS = {"visa": _visa, "mvtec2": _mvtec2, "mvtec": _mvtec, "mpdd": _mvtec}  # MPDD uses the MVTec AD layout


def load(name, root):
    return LOADERS[name](root)


def build_manifest(records, dataset, categories=None, n_ref=4, max_per_class=None, seed=0):
    """Test items with reference boxes and n_ref fixed good reference images."""
    rng = random.Random(seed)
    cats = sorted({r["category"] for r in records})
    if categories:
        cats = [c for c in cats if c in categories]
    items = []
    for c in cats:
        train_good = [r["image"] for r in records if r["category"] == c and r["split"] == "train" and r["label"] == "normal"]
        refs = rng.sample(train_good, min(n_ref, len(train_good)))
        test = [r for r in records if r["category"] == c and r["split"] == "test"]
        anom = [r for r in test if r["label"] == "anomaly"]
        norm = [r for r in test if r["label"] == "normal"]
        if max_per_class:
            anom = rng.sample(anom, min(max_per_class, len(anom)))
            norm = rng.sample(norm, min(max_per_class // 2, len(norm)))
        for r in anom + norm:
            img = cv2.imread(r["image"], cv2.IMREAD_UNCHANGED)
            h, w = img.shape[:2]
            boxes = mask_to_boxes(read_mask(r["mask"], (h, w))) if r["label"] == "anomaly" and r["mask"] else []
            if r["label"] == "anomaly" and not boxes:
                continue  # anomaly with no usable mask: cannot be scored
            items.append(dict(id=f"{dataset}/{c}/{Path(r['image']).stem}_{len(items)}", dataset=dataset,
                              category=c, image=r["image"], mask=r["mask"], label=r["label"],
                              width=w, height=h, gt_boxes=boxes, refs=refs))
    return items
