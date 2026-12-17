"""Make the VLM test subsets used in RESULTS.md from the full manifests.

  pcb60  first 15 defective images of each VisA pcb1-4 board
  sm90   all 90 defective sheet_metal images

    python bench/make_subsets.py --pcb bench_work/visa_pcb.jsonl --sm bench_work/sheet_metal.jsonl --out bench_work
"""
import argparse
import collections
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcb")
    ap.add_argument("--sm")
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


if __name__ == "__main__":
    main()
