"""Paired bootstrap: is method B better than method A on the same images?

    python bench/compare.py --manifest m.jsonl --a preds/a.jsonl --b preds/b.jsonl
Prints the mean difference in union IoU (B - A) and ACC@0.5, with 95% CIs and the
share of bootstrap samples where B wins. Only images present in both are used.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--n", type=int, default=5000)
    a = ap.parse_args()
    da, _ = S.score(a.manifest, a.a)
    db, _ = S.score(a.manifest, a.b)
    da = da[da.label == "anomaly"].set_index("id")
    db = db[db.label == "anomaly"].set_index("id")
    ids = da.index.intersection(db.index)
    x, y = da.loc[ids, "union_iou"].to_numpy(), db.loc[ids, "union_iou"].to_numpy()
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(ids), (a.n, len(ids)))
    for name, fa, fb in [("mIoU", x, y), ("ACC@0.5", (x >= .5).astype(float), (y >= .5).astype(float))]:
        d = fb[idx].mean(1) - fa[idx].mean(1)
        print(f"{name}: B-A = {fb.mean()-fa.mean():+.3f}  95% CI {np.percentile(d,2.5):+.3f} .. {np.percentile(d,97.5):+.3f}  P(B>A) = {(d>0).mean():.2f}  (n={len(ids)})")


if __name__ == "__main__":
    main()
