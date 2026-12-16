"""Score predicted boxes against a benchmark manifest.

Predictions: jsonl, one line per image: {"id": ..., "boxes": [[x0,y0,x1,y1], ...]}
(normalized 0-1). Lines with "error" set are counted as failed calls (no box).

Metrics on defective images
  union_iou    IoU between the union of predicted boxes and the union of reference
               boxes, rasterized. One number per image; robust to a defect being
               split into several boxes. ACC@t = share of images with union_iou >= t
               (same idea as the MMAD-BBox benchmark's ACC@IoU).
  mask_iou     IoU between the union of predicted boxes and the true defect pixels.
  hit          any predicted box touches a defect pixel.
  centre_hit   the centre of the largest predicted box lies inside a reference box.
  inst_R@0.5   share of reference boxes matched one-to-one at IoU >= 0.5.
  looseness    area(predicted union) / area(reference union); 1 = right size.
  no_box       no box at all on a defective image.
On good images
  false_box    a box on a defect-free image.

    python bench/score.py --manifest bench_work/visa_pcb.jsonl --pred bench_work/preds/x.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402

G = 512  # raster grid for union IoU


def raster(boxes, g=G):
    m = np.zeros((g, g), bool)
    for x0, y0, x1, y1 in boxes:
        a, b = int(np.floor(x0 * g)), int(np.ceil(x1 * g))
        c, d = int(np.floor(y0 * g)), int(np.ceil(y1 * g))
        m[max(c, 0):max(d, c + 1), max(a, 0):max(b, a + 1)] = True
    return m


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def greedy(gts, preds, thr):
    pairs = sorted(((iou(g, p), i, j) for i, g in enumerate(gts) for j, p in enumerate(preds)), reverse=True)
    ug, up, n = set(), set(), 0
    for v, i, j in pairs:
        if v < thr:
            break
        if i in ug or j in up:
            continue
        ug.add(i); up.add(j); n += 1
    return n


def clean(boxes):
    out = []
    for b in boxes or []:
        try:
            x0, y0, x1, y1 = [min(1.0, max(0.0, float(v))) for v in b[:4]]
        except (TypeError, ValueError):
            continue
        x0, x1 = sorted((x0, x1)); y0, y1 = sorted((y0, y1))
        if x1 - x0 > 1e-4 and y1 - y0 > 1e-4:
            out.append([x0, y0, x1, y1])
    return out


def score_item(it, boxes, mask_cache):
    r = dict(id=it["id"], category=it["category"], label=it["label"], n_pred=len(boxes))
    if it["label"] != "anomaly":
        r["false_box"] = float(len(boxes) > 0)
        return r
    gts = it["gt_boxes"]
    P, Gm = raster(boxes), raster(gts)
    u = (P | Gm).sum()
    r["union_iou"] = float((P & Gm).sum() / u) if u else 0.0
    if it.get("mask"):
        if it["mask"] not in mask_cache:
            m = data.read_mask(it["mask"])
            import cv2
            mask_cache[it["mask"]] = cv2.resize((m > 0).astype(np.uint8), (G, G), interpolation=cv2.INTER_NEAREST) > 0
        M = mask_cache[it["mask"]]
        um = (P | M).sum()
        r["mask_iou"] = float((P & M).sum() / um) if um else 0.0
        r["hit"] = float((P & M).any())
    if boxes:
        big = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        cx, cy = (big[0] + big[2]) / 2, (big[1] + big[3]) / 2
        r["centre_hit"] = float(any(g[0] <= cx <= g[2] and g[1] <= cy <= g[3] for g in gts))
        r["looseness"] = float(P.sum() / max(Gm.sum(), 1))
    else:
        r["centre_hit"] = 0.0
    r["n_gt"] = len(gts)
    r["inst_hit_0.5"] = greedy(gts, boxes, 0.5)
    r["inst_hit_0.3"] = greedy(gts, boxes, 0.3)
    r["no_box"] = float(len(boxes) == 0)
    return r


def summarize(df, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    a = df[df.label == "anomaly"]
    g = df[df.label != "anomaly"]
    s = {"defective_imgs": len(a), "good_imgs": len(g)}
    if len(a):
        ui = a.union_iou.to_numpy()
        s["mIoU"] = ui.mean()
        for t in (0.1, 0.3, 0.5):
            s[f"ACC@{t}"] = (ui >= t).mean()
        boots = rng.choice(ui, (n_boot, len(ui)))
        s["mIoU_ci"] = f"{np.percentile(boots.mean(1), 2.5):.3f}-{np.percentile(boots.mean(1), 97.5):.3f}"
        s["ACC@0.5_ci"] = f"{np.percentile((boots >= .5).mean(1), 2.5):.3f}-{np.percentile((boots >= .5).mean(1), 97.5):.3f}"
        if "mask_iou" in a:
            s["mask_IoU"] = a.mask_iou.mean()
            s["hit"] = a.hit.mean()
        s["centre_hit"] = a.centre_hit.mean()
        s["inst_R@0.5"] = a["inst_hit_0.5"].sum() / a.n_gt.sum()
        s["inst_R@0.3"] = a["inst_hit_0.3"].sum() / a.n_gt.sum()
        s["looseness_med"] = a.looseness.median() if "looseness" in a and a.looseness.notna().any() else float("nan")
        s["no_box"] = a.no_box.mean()
    if len(g):
        s["false_box"] = g.false_box.mean()
    return s


def load_preds(path):
    preds = {}
    for line in open(path):
        if line.strip():
            p = json.loads(line)
            preds[p["id"]] = [] if p.get("error") else clean(p.get("boxes"))
    return preds


def score(manifest, pred_path):
    items = [json.loads(l) for l in open(manifest) if l.strip()]
    preds = load_preds(pred_path)
    missing = [it["id"] for it in items if it["id"] not in preds]
    cache = {}
    rows = [score_item(it, preds.get(it["id"], []), cache) for it in items if it["id"] in preds]
    return pd.DataFrame(rows), missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pred", required=True, nargs="+")
    ap.add_argument("--per-category", action="store_true")
    ap.add_argument("--out", help="write the summary table to this csv")
    ap.add_argument("--cols", nargs="*", default=["defective_imgs", "mIoU", "ACC@0.3", "ACC@0.5", "ACC@0.5_ci",
                                                  "mask_IoU", "centre_hit", "inst_R@0.5", "looseness_med", "no_box", "false_box"],
                    help="columns to print (all are written to --out)")
    a = ap.parse_args()
    table = []
    for p in a.pred:
        df, missing = score(a.manifest, p)
        if missing:
            print(f"note: {p}: {len(missing)} manifest images have no prediction (not scored)")
        s = summarize(df); s = {"method": Path(p).stem, **s}
        table.append(s)
        if a.per_category:
            for c, d in df.groupby("category"):
                table.append({"method": f"  {Path(p).stem}:{c}", **summarize(d)})
    t = pd.DataFrame(table)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    show = ["method"] + [c for c in a.cols if c in t.columns]
    print(t[show].round(3).to_string(index=False))
    if a.out:
        t.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
