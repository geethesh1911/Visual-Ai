"""Tighten boxes using the anomaly map saved by anomaly_boxes.py (cheap, no SAM).

Inside each box (enlarged by CTX so a shifted box can still catch the defect),
keep map values >= REL x the local maximum, take the connected region that holds
the maximum, and return its bounding box. A box whose region is not clearly
anomalous (local max below the image's median * MIN_CONTRAST) is left alone.

    python bench/tighten_map.py --pred preds/loose_x2.jsonl --maps preds/dino_small_448_k4_aug_maps
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def tighten(m, b, rel, ctx, min_contrast):
    H, W = m.shape
    bw, bh = b[2] - b[0], b[3] - b[1]
    x0, y0 = max(0, int((b[0] - ctx * bw) * W)), max(0, int((b[1] - ctx * bh) * H))
    x1, y1 = min(W, int(np.ceil((b[2] + ctx * bw) * W))), min(H, int(np.ceil((b[3] + ctx * bh) * H)))
    if x1 <= x0 or y1 <= y0:
        return b
    roi = m[y0:y1, x0:x1].astype(np.float32)
    lo, hi = float(np.median(m)), float(roi.max())
    if hi < lo * min_contrast:
        return b
    t = lo + rel * (hi - lo)
    n, lab = cv2.connectedComponents((roi >= t).astype(np.uint8))
    peak = np.unravel_index(np.argmax(roi), roi.shape)
    comp = lab == lab[peak]
    ys, xs = np.nonzero(comp)
    return [(x0 + xs.min()) / W, (y0 + ys.min()) / H, (x0 + xs.max() + 1) / W, (y0 + ys.max() + 1) / H]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--maps", required=True)
    ap.add_argument("--rel", type=float, default=0.5)
    ap.add_argument("--ctx", type=float, default=0.25)
    ap.add_argument("--min-contrast", type=float, default=1.2)
    ap.add_argument("--out")
    a = ap.parse_args()
    out = a.out or str(Path(a.pred).with_name(Path(a.pred).stem + f"+map{a.rel}.jsonl"))
    with open(out, "w") as f:
        for l in open(a.pred):
            p = json.loads(l)
            mp = Path(a.maps) / (p["id"].replace("/", "__") + ".npy")
            if p.get("boxes") and mp.exists():
                m = np.load(mp).astype(np.float32)
                p = {**p, "boxes": [tighten(m, b, a.rel, a.ctx, a.min_contrast) for b in p["boxes"]]}
            f.write(json.dumps(p) + "\n")
    print("->", out)


if __name__ == "__main__":
    main()
