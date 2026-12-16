"""Try box-extraction rules on saved anomaly maps (no model runs needed).

Rules: peak (region >= rel * max), top-k regions, and score-normalised thresholds.
Pick rules on one dataset, then confirm them on another with --rules.

    python bench/sweep_rules.py --manifest bench_work/sheet_metal.jsonl --maps bench_work/preds_sm/<tag>_maps
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score as S  # noqa: E402
from anomaly_boxes import boxes_from_map  # noqa: E402


def apply(m, rel, k, base):
    lo = float(np.median(m)) if base == "median" else 0.0
    thr = lo + rel * (float(m.max()) - lo)
    return boxes_from_map(m, thr, max_boxes=k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--maps", required=True)
    ap.add_argument("--rules", nargs="*", help="e.g. 0.5:1:zero 0.6:3:median (rel:k:base); default = grid")
    a = ap.parse_args()
    items = [json.loads(l) for l in open(a.manifest) if l.strip() and json.loads(l)["label"] == "anomaly"]
    maps = {}
    for it in items:
        p = Path(a.maps) / (it["id"].replace("/", "__") + ".npy")
        if p.exists():
            maps[it["id"]] = np.load(p).astype(np.float32)
    items = [it for it in items if it["id"] in maps]
    if a.rules:
        grid = [(float(r.split(":")[0]), int(r.split(":")[1]), r.split(":")[2]) for r in a.rules]
    else:
        grid = list(itertools.product([0.3, 0.4, 0.5, 0.6, 0.7, 0.8], [1, 3, 5], ["zero", "median"]))
    rows, cache = [], {}
    for rel, k, base in grid:
        df = pd.DataFrame([S.score_item(it, apply(maps[it["id"]], rel, k, base), cache) for it in items])
        s = S.summarize(df, n_boot=200)
        rows.append({"rule": f"{rel}:{k}:{base}", **{c: s[c] for c in ["mIoU", "ACC@0.3", "ACC@0.5", "mask_IoU", "inst_R@0.5", "looseness_med"]}})
    t = pd.DataFrame(rows).sort_values("mIoU", ascending=False)
    print(f"{len(items)} defective images")
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
