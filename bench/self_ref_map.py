"""Zero-reference anomaly maps: compare each patch with the rest of the SAME image.

For parts with no good reference photo. On a uniform machined surface a scratch, pit or
stain is unlike most other patches of the same image. Score of a patch = cosine distance
to its k-th nearest other patch in the image (the k-th, not the 1st, so that the patches
of one defect do not vouch for each other). Patches within `--radius` grid cells are
ignored as neighbours (they overlap / are trivially similar).

Works for surface marks; cannot see a wrong or missing feature (that needs a model that
knows the part).

    python bench/self_ref_map.py --manifest bench_work/mpdd.jsonl --out bench_work/preds_mpdd --k 1 5 20
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anomaly_boxes import Featurizer, boxes_from_map, to_map  # noqa: E402


def self_dist(f, grid, ks, radius):
    """Distance to the k-th nearest patch of the same image, excluding a neighbourhood."""
    gh, gw = grid
    yy, xx = np.divmod(np.arange(gh * gw), gw)
    yy, xx = torch.as_tensor(yy, device=f.device), torch.as_tensor(xx, device=f.device)
    out = {k: torch.empty(f.shape[0], device=f.device) for k in ks}
    kmax = max(ks)
    for i in range(0, f.shape[0], 1024):
        s = f[i:i + 1024] @ f.T
        near = ((yy[i:i + 1024, None] - yy[None]).abs() <= radius) & ((xx[i:i + 1024, None] - xx[None]).abs() <= radius)
        s[near] = -1.0
        top = s.topk(kmax, dim=1).values  # descending similarity
        for k in ks:
            out[k][i:i + 1024] = 1 - top[:, k - 1]
    return {k: v.cpu().numpy() for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="facebook/dinov2-small")
    ap.add_argument("--side", type=int, default=448)
    ap.add_argument("--k", type=int, nargs="+", default=[1, 5, 20])
    ap.add_argument("--radius", type=int, default=1)
    ap.add_argument("--rel", type=float, default=0.5)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    items = [json.loads(l) for l in open(a.manifest) if l.strip()][: a.limit]
    fz = Featurizer(a.model, a.side)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tags = {k: f"self_{a.model.split('-')[-1]}_{a.side}_k{k}_r{a.radius}" for k in a.k}
    files = {k: open(out / f"{t}_peak.jsonl", "w") for k, t in tags.items()}
    for t in tags.values():
        (out / f"{t}_maps").mkdir(exist_ok=True)
    t0 = time.time()
    for i, it in enumerate(items):
        f, grid = fz(fz.load(it["image"]))
        for k, d in self_dist(f, grid, a.k, a.radius).items():
            m = to_map(d, grid)
            np.save(out / f"{tags[k]}_maps" / (it["id"].replace("/", "__") + ".npy"), m.astype(np.float16))
            files[k].write(json.dumps({"id": it["id"], "boxes": boxes_from_map(m, a.rel * m.max(), max_boxes=1)}) + "\n")
        if (i + 1) % 50 == 0:
            print(f"{i+1}/{len(items)}  {(time.time()-t0)/(i+1):.2f}s/img", flush=True)
    for f in files.values():
        f.close()
    print("done:", ", ".join(str(out / f"{t}_peak.jsonl") for t in tags.values()))


if __name__ == "__main__":
    main()
