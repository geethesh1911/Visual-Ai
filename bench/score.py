"""Compare complete sets of normalized predictions on the same images."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import greedy_match

G = 512  # raster grid for union IoU


def raster(boxes, g=G):
    m = np.zeros((g, g), bool)
    for x0, y0, x1, y1 in boxes:
        a, b = int(np.floor(x0 * g)), int(np.ceil(x1 * g))
        c, d = int(np.floor(y0 * g)), int(np.ceil(y1 * g))
        m[max(c, 0) : max(d, c + 1), max(a, 0) : max(b, a + 1)] = True
    return m


def valid_box(box):
    if not isinstance(box, list) or len(box) != 4 or not all(type(v) in (float, int) for v in box):
        return False
    x, y, u, v = box
    return 0 <= x < u <= 1 and 0 <= y < v <= 1 and min(u - x, v - y) > 1e-4


def localization(it, boxes):
    gt = it["gt_boxes"]
    a, b = raster(boxes), raster(gt)
    union = (a | b).sum()
    return dict(
        union_iou=float((a & b).sum() / union) if union else 0.0,
        matches=len(greedy_match(gt, boxes, 0.5)),
        n_gt=len(gt),
    )


def read(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]


def checked(path, ids):
    rows = read(path)
    if len(rows) != len(ids) or {r["id"] for r in rows} != ids:
        raise ValueError(f"{path} has missing, duplicate or unknown predictions")
    if any(
        r.get("error") or not isinstance(r.get("boxes"), list) or not all(map(valid_box, r["boxes"]))
        for r in rows
    ):
        raise ValueError(f"{path} has errors or invalid predictions")
    return {r["id"]: r["boxes"] for r in rows}


def compare(items, methods, pairs, sheet):
    curves = {}
    clean = [i for i in items if i["label"] == "normal"]
    bad = [i for i in items if i["label"] == "anomaly"]
    groups = [Path(i["image"]).stem.split("_")[0] if sheet else i["id"] for i in bad]
    if not bad:
        raise ValueError("No defective images to score")
    _, g = np.unique(groups, return_inverse=True)
    n = int(g.max() + 1)
    idx = np.random.default_rng(88).integers(n, size=(10000, n))
    for name, preds in methods.items():
        scores = [localization(i, preds[i["id"]]) for i in bad]
        a = np.array([r["union_iou"] for r in scores])
        recall = sum(r["matches"] for r in scores) / sum(r["n_gt"] for r in scores)
        fb = sum(bool(preds[i["id"]]) for i in clean)
        curves[name] = np.stack([a, (a >= 0.5).astype(float)])
        print(f"{name:16} {a.mean():.4f} {(a >= 0.5).mean():.4f} {recall:.4f} {fb}/{len(clean)}")
    for old, new in pairs:
        diff = curves[new] - curves[old]
        means = np.stack([diff[:, g == j].mean(1) for j in range(n)])
        boot = means[idx].mean(1)
        print(
            f"{new} vs {old}, paired 95% CI ({n} units)",
            np.round(np.percentile(boot, [2.5, 97.5], axis=0).T, 4).tolist(),
        )


def report(items, folder, names):
    ids = {it["id"] for it in items}
    if len(ids) != len(items):
        raise ValueError("Duplicate image IDs")
    methods = {k: checked(folder / (k + ".jsonl"), ids) for k in names}
    splits = {"all": items}
    if all("roi" in it for it in items):
        splits = {
            key: [it for it in items if it["id"].startswith(key + "/")] for key in ("plain", "clutter")
        }
    for name, subset in splits.items():
        print(name, "mIoU, accuracy at 0.5, instance recall at 0.5, boxes on clean")
        pairs = [
            (name, "result") for name in ("focused", "raw") if name in methods and "result" in methods
        ]
        compare(subset, methods, pairs, all(it.get("category") == "sheet_metal" for it in subset))
        if name != "all":
            for key, predictions in methods.items():
                outside = missing = 0
                for it in subset:
                    boxes = predictions[it["id"]]
                    if not boxes:
                        missing += 1
                        continue
                    x, y, u, v = boxes[0]
                    l, t, r, b = it["roi"]
                    outside += int(not (l <= (x + u) / 2 <= r and t <= (y + v) / 2 <= b))
                print(key, "outside original", outside, "missing", missing, "total", len(subset))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--methods", nargs="+", default=["raw", "focused", "seed", "result"])
    args = parser.parse_args()
    report(read(args.manifest), args.folder, args.methods)
