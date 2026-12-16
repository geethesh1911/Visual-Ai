"""Step 6: score boxes against the reference boxes you drew.

Score the AI:
    python scripts/evaluate_boxes.py --gt work/labels/labels_A.jsonl --pred work/predictions.csv
Score annotator B against annotator A (the human ceiling):
    python scripts/evaluate_boxes.py --gt work/labels/labels_A.jsonl --pred-labels work/labels/labels_B.jsonl
Add --overlays work/eval_overlays to save images (green = reference, red = predicted).

Only images labelled 'boxed' or 'no_defect' are scored ('unsure' is excluded).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import area, greedy_match, iou  # noqa: E402

THRESHOLDS = (0.1, 0.3, 0.5, 0.75)


def load_labels(path):
    recs = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    out = {}
    for r in recs:
        w, h = r["width"], r["height"]
        r["nboxes"] = [[b[0] / w, b[1] / h, b[2] / w, b[3] / h] for b in r["boxes"]]
        out[r["file"].strip().lower()] = r  # later record wins
    return out


def load_pred_csv(path, pick):
    df = pd.read_csv(path)
    if "box_info" in df:
        n_missing = df.loc[df["box_info"] == "missing", "row_id"].nunique()
        df = df[df["box_info"] != "missing"]
        if n_missing:
            print(f"[note] {n_missing} AI results have no box information saved; they are left out.")
    out, dup = {}, 0
    for row_id, g in df.groupby("row_id", sort=True):
        name = str(g["image_name"].iloc[0]).strip().lower()
        boxes = g.dropna(subset=["x0"])[["x0", "y0", "x1", "y1"]].values.tolist() if "x0" in g else []
        if name in out:
            dup += 1
            if pick == "first":
                continue
        out[name] = {"boxes": boxes, "defect": g["defect"].iloc[0]}
    if dup:
        print(f"[note] {dup} images have more than one AI result; using the {pick} one (--pick to change).")
    return out


def score_image(gts, preds):
    r = {"n_gt": len(gts), "n_pred": len(preds)}
    for t in THRESHOLDS:
        r[f"tp@{t}"] = len(greedy_match(gts, preds, t))
    # best IoU for each reference box (0 if nothing overlaps)
    best = [max((iou(g, p) for p in preds), default=0.0) for g in gts]
    r["sum_best_iou"] = float(sum(best))
    r["center_hits"] = sum(
        any(g[0] <= (p[0] + p[2]) / 2 <= g[2] and g[1] <= (p[1] + p[3]) / 2 <= g[3] for p in preds) for g in gts)
    r["loose_ratios"] = [area(preds[j]) / area(gts[i]) for i, j, _ in greedy_match(gts, preds, 0.1)
                         if area(gts[i]) > 0]
    return r


def summarise(per, label=""):
    boxed = [p for p in per if p["status"] == "boxed"]
    clean = [p for p in per if p["status"] == "no_defect"]
    n_gt = sum(p["n_gt"] for p in boxed)
    n_pred_boxed = sum(p["n_pred"] for p in boxed)
    res = {"group": label or "ALL", "images_with_defect": len(boxed), "images_no_defect": len(clean),
           "reference_boxes": n_gt, "predicted_boxes_on_defect_images": n_pred_boxed}
    if n_gt:
        for t in THRESHOLDS:
            res[f"recall@IoU{t}"] = sum(p[f"tp@{t}"] for p in boxed) / n_gt
        res["precision@IoU0.5"] = sum(p["tp@0.5"] for p in boxed) / n_pred_boxed if n_pred_boxed else float("nan")
        res["mean_best_IoU"] = sum(p["sum_best_iou"] for p in boxed) / n_gt
        res["center_hit_rate"] = sum(p["center_hits"] for p in boxed) / n_gt
        ratios = [x for p in boxed for x in p["loose_ratios"]]
        res["looseness_median(pred/ref area)"] = float(np.median(ratios)) if ratios else float("nan")
        res["defect_images_with_no_box"] = sum(p["n_pred"] == 0 for p in boxed) / len(boxed)
    if clean:
        res["clean_images_with_a_box"] = sum(p["n_pred"] > 0 for p in clean) / len(clean)
    return res


def bootstrap(per, n=1000, seed=0):
    boxed = [p for p in per if p["status"] == "boxed"]
    if len(boxed) < 5:
        return {}
    rng = np.random.default_rng(seed)
    stats = {"recall@IoU0.5": [], "mean_best_IoU": [], "center_hit_rate": []}
    for _ in range(n):
        s = [boxed[i] for i in rng.integers(0, len(boxed), len(boxed))]
        g = sum(p["n_gt"] for p in s)
        stats["recall@IoU0.5"].append(sum(p["tp@0.5"] for p in s) / g)
        stats["mean_best_IoU"].append(sum(p["sum_best_iou"] for p in s) / g)
        stats["center_hit_rate"].append(sum(p["center_hits"] for p in s) / g)
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in stats.items()}


def draw(out_dir, rec, preds):
    import cv2
    from common import read_image, write_image
    img = read_image(rec["path"])
    if img is None:
        return
    h, w = img.shape[:2]
    t = max(2, int(round(max(h, w) / 400)))
    for b in rec["nboxes"]:
        cv2.rectangle(img, (int(b[0] * w), int(b[1] * h)), (int(b[2] * w), int(b[3] * h)), (0, 200, 0), t)
    for b in preds:
        cv2.rectangle(img, (int(b[0] * w), int(b[1] * h)), (int(b[2] * w), int(b[3] * h)), (0, 0, 255), t)
    write_image(Path(out_dir) / rec["file"], img)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True, help="labels_X.jsonl used as the reference")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pred", help="predictions.csv from extract_predictions.py")
    src.add_argument("--pred-labels", help="another annotator's labels_Y.jsonl")
    ap.add_argument("--pick", choices=["first", "last"], default="last")
    ap.add_argument("--group-level", type=int, default=0,
                    help="break results down by folder: 1 = parent folder, 2 = the folder above it, ...")
    ap.add_argument("--overlays", help="folder to save green/red comparison images")
    ap.add_argument("--out", default="work/eval")
    args = ap.parse_args()

    gt = load_labels(args.gt)
    if args.pred:
        pred = load_pred_csv(args.pred, args.pick)
    else:
        pred = {k: {"boxes": v["nboxes"], "defect": v["status"] == "boxed"}
                for k, v in load_labels(args.pred_labels).items() if v["status"] in ("boxed", "no_defect")}

    per, missing = [], 0
    for name, rec in gt.items():
        if rec["status"] not in ("boxed", "no_defect"):
            continue
        if name not in pred:
            missing += 1
            continue
        preds = pred[name]["boxes"]
        r = score_image(rec["nboxes"], preds)
        r.update({"file": rec["file"], "status": rec["status"]})
        parts = Path(rec["path"]).parts
        r["group"] = parts[-1 - args.group_level] if 0 < args.group_level < len(parts) else ""
        per.append(r)
        if args.overlays:
            draw(args.overlays, rec, preds)
    if not per:
        sys.exit(f"No overlapping images between reference and predictions (missing: {missing}).")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{k: v for k, v in p.items() if k != "loose_ratios"} for p in per]).to_csv(
        out / "per_image.csv", index=False)
    rows = [summarise(per)]
    if args.group_level:
        for gname in sorted({p["group"] for p in per}):
            rows.append(summarise([p for p in per if p["group"] == gname], gname))
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)

    print("=== SUMMARY (numbers only; safe to share) ===")
    print(f"reference images without a prediction (skipped): {missing}")
    for k, v in rows[0].items():
        print(f"{k:<36}: {v:.3f}" if isinstance(v, float) else f"{k:<36}: {v}")
    ci = bootstrap(per)
    if ci:
        print("\n95% bootstrap intervals (resampling images):")
        for k, (lo, hi) in ci.items():
            print(f"  {k:<20}: {lo:.3f} - {hi:.3f}")
    if len(rows) > 1:
        print("\nBy group:")
        print(summary.to_string(index=False))
    print(f"\nWrote {out / 'summary.csv'} and {out / 'per_image.csv'}")


if __name__ == "__main__":
    main()
