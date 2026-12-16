"""Simulate 'right place, too loose' boxes from the reference boxes.

Each reference box is scaled by --scale around its centre and shifted by up to
--jitter of its own size, then clipped. All boxes of an image can also be merged
into one (--merge), like a model drawing one big box around several scratches.
Use it to test box tightening separately from detection errors.

    python bench/loosen_boxes.py --manifest m.jsonl --scale 2 --out preds/loose_x2.jsonl
"""
import argparse
import json
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--jitter", type=float, default=0.15)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    with open(a.out, "w") as f:
        for l in open(a.manifest):
            it = json.loads(l)
            boxes = it["gt_boxes"]
            if a.merge and boxes:
                boxes = [[min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]]
            out = []
            for x0, y0, x1, y1 in boxes:
                w, h = (x1 - x0) * a.scale, (y1 - y0) * a.scale
                cx = (x0 + x1) / 2 + rng.uniform(-a.jitter, a.jitter) * (x1 - x0)
                cy = (y0 + y1) / 2 + rng.uniform(-a.jitter, a.jitter) * (y1 - y0)
                out.append([max(0, cx - w / 2), max(0, cy - h / 2), min(1, cx + w / 2), min(1, cy + h / 2)])
            f.write(json.dumps({"id": it["id"], "boxes": out}) + "\n")
    print("->", a.out)


if __name__ == "__main__":
    main()
