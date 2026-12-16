"""Trivial baselines every real method must beat.

  whole    one box covering the whole image (what a lazy model does)
  centre   one box over the central 50% x 50%
  random   one random box of the median reference-box size (seeded)

    python bench/trivial_boxes.py --manifest bench_work/sheet_metal.jsonl --out bench_work/preds
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    items = [json.loads(l) for l in open(a.manifest) if l.strip()]
    sizes = [(b[2] - b[0], b[3] - b[1]) for it in items for b in it["gt_boxes"]]
    mw, mh = (float(np.median([s[0] for s in sizes])), float(np.median([s[1] for s in sizes]))) if sizes else (0.1, 0.1)
    rng = random.Random(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fs = {k: open(out / f"trivial_{k}.jsonl", "w") for k in ("whole", "centre", "random")}
    for it in items:
        x, y = rng.uniform(0, 1 - mw), rng.uniform(0, 1 - mh)
        rows = {"whole": [[0, 0, 1, 1]], "centre": [[.25, .25, .75, .75]], "random": [[x, y, x + mw, y + mh]]}
        for k, f in fs.items():
            f.write(json.dumps({"id": it["id"], "boxes": rows[k]}) + "\n")
    for f in fs.values():
        f.close()
    print("written:", ", ".join(str(out / f"trivial_{k}.jsonl") for k in fs))


if __name__ == "__main__":
    main()
