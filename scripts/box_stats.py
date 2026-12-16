"""Size and position statistics of the AI's boxes (no reference boxes or QA knowledge needed).

    python scripts/box_stats.py --pred work/predictions.csv --triage work/triage.csv

Reports how much of the image each box covers, how many boxes touch the image edge,
and how many boxes sit on images you marked junk/blurry/duplicate in triage.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--triage", help="triage.csv, to count boxes on junk images")
    args = ap.parse_args()

    df = pd.read_csv(args.pred)
    if "box_info" in df:
        df = df[df["box_info"] != "missing"]
    b = df.dropna(subset=["x0"]).copy()
    b["area_frac"] = (b.x1 - b.x0) * (b.y1 - b.y0)
    b["touches_edge"] = (b[["x0", "y0"]].min(axis=1) <= 0.01) | (b[["x1", "y1"]].max(axis=1) >= 0.99)
    per_img = b.groupby("row_id").size()

    print("=== BOX STATISTICS (numbers only; safe to share) ===")
    print(f"AI results with box info : {df['row_id'].nunique()}")
    print(f"boxes                    : {len(b)}")
    print(f"boxes per flagged result : median {per_img.median():.0f}, max {per_img.max() if len(per_img) else 0}")
    if len(b):
        q = np.percentile(b.area_frac, [10, 25, 50, 75, 90]) * 100
        print("share of image covered by one box (%):")
        print(f"  10th {q[0]:.1f} | 25th {q[1]:.1f} | median {q[2]:.1f} | 75th {q[3]:.1f} | 90th {q[4]:.1f}")
        for t in (0.05, 0.10, 0.25, 0.50):
            print(f"  boxes covering more than {int(t * 100):>2}% of the image: {(b.area_frac > t).mean() * 100:.0f}%")
        print(f"boxes touching the image edge : {b.touches_edge.mean() * 100:.0f}%")

    if args.triage:
        t = pd.read_csv(args.triage)
        t["name"] = t["path"].map(lambda p: Path(str(p)).name.strip().lower())
        dec = dict(zip(t["name"], t["decision"]))
        b["decision"] = b["image_name"].astype(str).str.strip().str.lower().map(dec).fillna("not in image folders")
        print("\nboxes by your triage decision for that image:")
        print(b.groupby("decision").size().to_string())


if __name__ == "__main__":
    main()
