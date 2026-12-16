"""Step 4: draw the AI's boxes onto the images, so you can see what it actually marked.

    python scripts/draw_predictions.py --pred work/predictions.csv --images path/to/amc_mumbai path/to/pes_suzhou --out work/overlays

Red = AI box (number = box index). Top bar = AI verdict and confidence.
If boxes look rotated 90 degrees relative to the defects, re-run with --ignore-exif.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import find_images, index_by_name, read_image, write_image  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--out", default="work/overlays")
    ap.add_argument("--ignore-exif", action="store_true")
    ap.add_argument("--only-with-boxes", action="store_true")
    args = ap.parse_args()

    pred = pd.read_csv(args.pred)
    idx = index_by_name(find_images(args.images))
    out = Path(args.out)
    drawn = missing = 0
    for row_id, g in pred.groupby("row_id", sort=True):
        name = str(g["image_name"].iloc[0]).strip()
        boxes = g.dropna(subset=["x0"]) if "x0" in g else g.iloc[0:0]
        if args.only_with_boxes and boxes.empty:
            continue
        p = idx.get(name.lower())
        if p is None:
            missing += 1
            continue
        img = read_image(p, ignore_exif=args.ignore_exif)
        if img is None:
            missing += 1
            continue
        h, w = img.shape[:2]
        t = max(2, int(round(max(h, w) / 400)))
        for _, b in boxes.iterrows():
            p0 = (int(b.x0 * w), int(b.y0 * h))
            p1 = (int(b.x1 * w), int(b.y1 * h))
            cv2.rectangle(img, p0, p1, (0, 0, 255), t)
            cv2.putText(img, str(int(b.box_idx)), (p0[0] + 3, p0[1] + 12 * t), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4 * t, (0, 0, 255), max(1, t // 2), cv2.LINE_AA)
        if "box_info" in g and g["box_info"].iloc[0] == "missing":
            continue
        verdict = g["defect"].iloc[0]
        conf = g["confidence"].iloc[0]
        txt = f"AI defect={verdict} conf={conf} boxes={len(boxes)} row={row_id}"
        bar = 14 * t
        cv2.rectangle(img, (0, 0), (w, bar), (0, 0, 0), -1)
        cv2.putText(img, txt, (6, int(bar * 0.75)), cv2.FONT_HERSHEY_SIMPLEX, 0.35 * t, (255, 255, 255),
                    max(1, t // 2), cv2.LINE_AA)
        write_image(out / f"row{int(row_id):05d}_{Path(name).stem}.jpg", img)
        drawn += 1
    print(f"Drew {drawn} images into {out}. Not found or unreadable: {missing}.")


if __name__ == "__main__":
    main()
