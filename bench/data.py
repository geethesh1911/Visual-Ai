"""Build benchmark manifests from MPDD, VisA or MVTec pixel masks.
Merge nearby fragments and discard components below 0.01% of image area.
"""

import argparse
import collections
import csv
import json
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
        out.append(
            dict(
                category=r["object"],
                split=r["split"],
                label=r["label"],
                image=str(root / r["image"]),
                mask=str(root / r["mask"]) if r.get("mask") else None,
            )
        )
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
            out.append(
                dict(
                    category=cat.name,
                    split="test",
                    label="anomaly",
                    image=str(p),
                    mask=str(m) if m.exists() else None,
                )
            )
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
                    out.append(
                        dict(category=cat.name, split="test", label="normal", image=str(p), mask=None)
                    )
                else:
                    m = cat / "ground_truth" / d.name / (p.stem + "_mask.png")
                    out.append(
                        dict(
                            category=cat.name,
                            split="test",
                            label="anomaly",
                            image=str(p),
                            mask=str(m) if m.exists() else None,
                            defect=d.name,
                        )
                    )
    return out


LOADERS = {
    "visa": _visa,
    "mvtec2": _mvtec2,
    "mvtec": _mvtec,
    "mpdd": _mvtec,
}  # MPDD uses the MVTec AD layout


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
        train_good = [
            r["image"]
            for r in records
            if r["category"] == c and r["split"] == "train" and r["label"] == "normal"
        ]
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
            boxes = (
                mask_to_boxes(read_mask(r["mask"], (h, w)))
                if r["label"] == "anomaly" and r["mask"]
                else []
            )
            if r["label"] == "anomaly" and not boxes:
                continue  # anomaly with no usable mask: cannot be scored
            items.append(
                dict(
                    id=f"{dataset}/{c}/{Path(r['image']).stem}_{len(items)}",
                    dataset=dataset,
                    category=c,
                    image=r["image"],
                    mask=r["mask"],
                    label=r["label"],
                    width=w,
                    height=h,
                    gt_boxes=boxes,
                    refs=refs,
                )
            )
    return items


def partition(items, challenge):
    rng = random.Random(121)
    groups = collections.defaultdict(list)
    for it in items:
        if it["id"] not in challenge:
            groups[it["category"], it["label"]].append(it["id"])
    dev = set()
    for (category, _), group in groups.items():
        if category == "sheet_metal":
            dev.update(
                i for i in group if int(i.split("/")[-1].split("_")[0]) < (6 if len(group) > 24 else 2)
            )
        else:
            dev.update(rng.sample(group, len(group) // 4))
    return dev


def split(items, path):
    # Match the original MPDD split by reserving the first 30 challenge images.
    challenge = set()
    if items and items[0]["dataset"] == "mpdd":
        rng = random.Random(0)
        selected = []
        for cat in sorted({i["category"] for i in items}):
            group = [i["id"] for i in items if i["category"] == cat and i["label"] == "anomaly"]
            selected.extend(rng.sample(group, min(10, len(group))))
        challenge = set(selected[:30])
    dev = partition(items, challenge)
    for key, subset in [("dev", dev), ("test", {i["id"] for i in items} - dev)]:
        dest = path.with_suffix("." + key + ".jsonl")
        dest.write_text("".join(json.dumps(i) + "\n" for i in items if i["id"] in subset))
        print(dest, len(subset))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(LOADERS))
    ap.add_argument("--root", required=True)
    ap.add_argument("--categories", nargs="*")
    ap.add_argument("--n-ref", type=int, default=4, help="good reference images per category")
    ap.add_argument(
        "--max-per-class", type=int, help="cap anomalous images per category (normals = half)"
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", action="store_true", help="Also write development and test manifests.")
    a = ap.parse_args()
    items = build_manifest(
        load(a.dataset, a.root), a.dataset, a.categories, a.n_ref, a.max_per_class, a.seed
    )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    if a.split:
        split(items, Path(a.out))
    n_a = sum(i["label"] == "anomaly" for i in items)
    nb = sum(len(i["gt_boxes"]) for i in items)
    print(
        f"{len(items)} test images ({n_a} defective, {len(items) - n_a} good), {nb} reference boxes -> {a.out}"
    )


if __name__ == "__main__":
    main()
