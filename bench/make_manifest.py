"""Build a benchmark manifest (jsonl) from a public dataset.

    python bench/make_manifest.py --dataset visa --root data/VisA --categories pcb1 pcb2 pcb3 pcb4 --out bench_work/visa_pcb.jsonl
    python bench/make_manifest.py --dataset mvtec2 --root data/mvtec_ad_2 --categories sheet_metal --out bench_work/sheet_metal.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(data.LOADERS))
    ap.add_argument("--root", required=True)
    ap.add_argument("--categories", nargs="*")
    ap.add_argument("--n-ref", type=int, default=4, help="good reference images per category")
    ap.add_argument("--max-per-class", type=int, help="cap anomalous images per category (normals = half)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = data.build_manifest(data.load(a.dataset, a.root), a.dataset, a.categories,
                                a.n_ref, a.max_per_class, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    n_a = sum(i["label"] == "anomaly" for i in items)
    nb = sum(len(i["gt_boxes"]) for i in items)
    print(f"{len(items)} test images ({n_a} defective, {len(items)-n_a} good), {nb} reference boxes -> {a.out}")


if __name__ == "__main__":
    main()
