"""Make the VLM test subsets used in RESULTS.md from the full manifests.

  pcb60  first 15 defective images of each VisA pcb1-4 board
  sm90   all 90 defective sheet_metal images
  mpdd60 10 random defective images (seed 0) of each MPDD metal part

    python bench/make_subsets.py --pcb bench_work/visa_pcb.jsonl --sm bench_work/sheet_metal.jsonl --mpdd bench_work/mpdd.jsonl --out bench_work
"""
import argparse
import collections
import json
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcb")
    ap.add_argument("--sm")
    ap.add_argument("--mpdd")
    ap.add_argument("--out", default="bench_work")
    a = ap.parse_args()
    out = Path(a.out)
    if a.pcb:
        c, rows = collections.Counter(), []
        for l in open(a.pcb):
            i = json.loads(l)
            if i["label"] == "anomaly" and c[i["category"]] < 15:
                rows.append(i); c[i["category"]] += 1
        (out / "pcb60.jsonl").write_text("".join(json.dumps(i) + "\n" for i in rows))
        print(len(rows), "->", out / "pcb60.jsonl")
    if a.sm:
        rows = [json.loads(l) for l in open(a.sm) if json.loads(l)["label"] == "anomaly"]
        (out / "sm90.jsonl").write_text("".join(json.dumps(i) + "\n" for i in rows))
        print(len(rows), "->", out / "sm90.jsonl")
    if a.mpdd:
        rng = random.Random(0)
        items = [json.loads(l) for l in open(a.mpdd)]
        rows = []
        for cat in sorted({i["category"] for i in items}):
            anom = [i for i in items if i["category"] == cat and i["label"] == "anomaly"]
            rows += rng.sample(anom, min(10, len(anom)))
        (out / "mpdd60.jsonl").write_text("".join(json.dumps(i) + "\n" for i in rows))
        print(len(rows), "->", out / "mpdd60.jsonl")


if __name__ == "__main__":
    main()
