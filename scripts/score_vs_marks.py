"""Score defect boxes against the circles/boxes an inspector drew (found by remove_marks.py).

A drawn circle is a rough reference: the defect is somewhere inside it, and the circle is
usually much bigger than the defect. So the main score is "hit": the centre of a predicted box
lies inside the drawn shape. IoU with the shape is shown too, but read it loosely.

    python scripts/score_vs_marks.py --marks work/cleaned/marks.jsonl \\
        --pred app=work/predictions.csv gemini=work/gemini/predictions.csv --overlays work/compare

Only images with at least one closed drawn shape, not rejected in review, are scored, and
only images every method has an answer for (a fair, paired comparison).
Caution: if a method saw the images WITH the marks (the app's original predictions did), it
could simply have boxed the drawn circle; its score is then too optimistic.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import read_image, write_image  # noqa: E402

COLORS = [(0, 0, 255), (255, 120, 0), (0, 200, 255), (255, 0, 255), (0, 128, 255)]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def load_pred(path):
    d = pd.read_csv(path)
    d["image_name"] = d["image_name"].astype(str).str.strip()
    out = {}
    for name, g in d.groupby("image_name"):
        bx = g[g["box_info"] == "boxes"][["x0", "y0", "x1", "y1"]].dropna().values.tolist()
        out[name.lower()] = [[float(v) for v in b] for b in bx]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--marks", default="work/cleaned/marks.jsonl")
    ap.add_argument("--pred", nargs="+", required=True, help="name=predictions.csv ...")
    ap.add_argument("--overlays", help="folder for pictures: green = drawn shape, colours = methods")
    a = ap.parse_args()

    recs = [json.loads(l) for l in open(a.marks)]
    rv = Path(a.marks).parent / "review.csv"
    rej = set(pd.read_csv(rv).query("decision == 'rejected'")["image_name"]) if rv.exists() else set()
    recs = [r for r in recs if r["loops"] and r["image_name"] not in rej]
    preds = {}
    for spec in a.pred:
        name, path = spec.split("=", 1)
        preds[name] = load_pred(path)
    recs = [r for r in recs if all(r["image_name"].lower() in p for p in preds.values())]
    print(f"{len(recs)} images with a drawn shape and an answer from every method")
    if not recs:
        return
    rows = []
    for r in recs:
        refs = [l["inner"] for l in r["loops"]]
        for name, p in preds.items():
            bx = p[r["image_name"].lower()]
            hit = any(rf[0] <= (b[0] + b[2]) / 2 <= rf[2] and rf[1] <= (b[1] + b[3]) / 2 <= rf[3] for b in bx for rf in refs)
            best = max((iou(b, rf) for b in bx for rf in refs), default=0.0)
            area = np.mean([(b[2] - b[0]) * (b[3] - b[1]) for b in bx]) if bx else np.nan
            rows.append({"image": r["image_name"], "method": name, "hit": hit, "iou": best,
                         "no_box": not bx, "n_boxes": len(bx), "box_area": area})
    df = pd.DataFrame(rows)
    rng = np.random.default_rng(0)
    print(f"\n{'method':12s} {'hit':>6s} {'95% CI':>13s} {'mean IoU':>9s} {'IoU>=0.3':>9s} {'no box':>7s} {'boxes/img':>9s}")
    for name, g in df.groupby("method", sort=False):
        h = g["hit"].values.astype(float)
        bs = [rng.choice(h, len(h)).mean() for _ in range(2000)]
        print(f"{name:12s} {h.mean():6.1%} {np.percentile(bs, 2.5):6.1%}-{np.percentile(bs, 97.5):5.1%} "
              f"{g['iou'].mean():9.3f} {(g['iou'] >= 0.3).mean():9.1%} {g['no_box'].mean():7.1%} {g['n_boxes'].mean():9.2f}")
    if len(preds) == 2:
        n1, n2 = list(preds)
        w = df.pivot(index="image", columns="method", values="hit")
        print(f"\npaired: only {n1} hit {int((w[n1] & ~w[n2]).sum())}, only {n2} hit {int((w[n2] & ~w[n1]).sum())}, "
              f"both {int((w[n1] & w[n2]).sum())}, neither {int((~w[n1] & ~w[n2]).sum())}")
    out_csv = Path(a.marks).parent / "scores_vs_marks.csv"
    df.to_csv(out_csv, index=False)
    print(f"per-image scores: {out_csv}")

    if a.overlays:
        od = Path(a.overlays)
        for r in recs:
            img = read_image(r["cleaned"])
            h, w = img.shape[:2]; t = max(2, int(0.004 * min(h, w)))
            for l in r["loops"]:
                x0, y0, x1, y1 = l["inner"]
                cv2.rectangle(img, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), (0, 200, 0), t)
            for k, (name, p) in enumerate(preds.items()):
                c = COLORS[k % len(COLORS)]
                for b in p[r["image_name"].lower()]:
                    cv2.rectangle(img, (int(b[0] * w), int(b[1] * h)), (int(b[2] * w), int(b[3] * h)), c, t)
                cv2.putText(img, name, (10, 40 + 40 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.2, c, 3, cv2.LINE_AA)
            write_image(od / (Path(r["cleaned"]).stem + ".jpg"), img)
        print(f"pictures: {od}  (green = drawn by the inspector)")


if __name__ == "__main__":
    main()
