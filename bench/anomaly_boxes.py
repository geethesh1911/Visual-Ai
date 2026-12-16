"""Few-shot anomaly-map boxes (AnomalyDINO-style, training-free).

For each test image: DINOv2 patch features are compared with the patch features of
a few good reference images of the same part (nearest-neighbour cosine distance).
Patches unlike anything in the good references light up. The map is smoothed and
turned into boxes.

Two box rules:
  calibrated  threshold learned from the good references only (leave-one-out),
              so a good image can get no box. Honest; no test labels used.
  peak        assume the image is defective (as when the app already flagged it)
              and box the region around the strongest peak (>= REL * max).

Reference: Damm et al., "AnomalyDINO: Boosting Patch-based Few-shot Anomaly
Detection with DINOv2", WACV 2025.

    python bench/anomaly_boxes.py --manifest bench_work/visa_pcb.jsonl --out bench_work/preds
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoModel

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class Featurizer:
    def __init__(self, name="facebook/dinov2-small", side=448, tile=0):
        self.model = AutoModel.from_pretrained(name).eval()
        self.side = side
        self.tile = tile  # >0: cut into square tiles of `side` px (at this scale: short side -> tile*side)
        self.patch = self.model.config.patch_size

    def load(self, path):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    @torch.no_grad()
    def __call__(self, rgb):
        if self.tile:
            return self.tiled(rgb)
        return self.single(rgb)

    @torch.no_grad()
    def tiled(self, rgb):
        """Resize so the short side spans `tile` tiles of `side` px, run each tile,
        stitch the patch grids. Cost grows linearly with image area."""
        h, w = rgb.shape[:2]
        p = self.patch
        t = self.side // p  # patches per tile side
        s = self.tile * self.side / min(h, w)
        gh, gw = max(t, round(h * s / p)), max(t, round(w * s / p))
        x = cv2.resize(rgb, (gw * p, gh * p), interpolation=cv2.INTER_AREA)
        x = ((x.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)
        out = torch.zeros(gh, gw, self.model.config.hidden_size)
        ys = list(range(0, gh - t + 1, t)) + ([gh - t] if gh % t else [])
        xs = list(range(0, gw - t + 1, t)) + ([gw - t] if gw % t else [])
        for y in ys:
            for x0 in xs:
                crop = x[:, y * p:(y + t) * p, x0 * p:(x0 + t) * p][None]
                f = self.model(pixel_values=torch.from_numpy(np.ascontiguousarray(crop))).last_hidden_state[0, 1:]
                out[y:y + t, x0:x0 + t] = f.reshape(t, t, -1)
        f = torch.nn.functional.normalize(out.reshape(gh * gw, -1), dim=-1)
        return f, (gh, gw)

    @torch.no_grad()
    def single(self, rgb):
        h, w = rgb.shape[:2]
        s = self.side / min(h, w)
        gh, gw = max(1, round(h * s / self.patch)), max(1, round(w * s / self.patch))
        x = cv2.resize(rgb, (gw * self.patch, gh * self.patch), interpolation=cv2.INTER_AREA)
        x = ((x.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
        out = self.model(pixel_values=torch.from_numpy(x)).last_hidden_state[0, 1:]
        f = torch.nn.functional.normalize(out, dim=-1)
        return f, (gh, gw)


def nn_dist(f, bank, chunk=2048):
    """1 - max cosine similarity to the bank, in chunks to bound memory."""
    out = torch.empty(f.shape[0])
    for i in range(0, f.shape[0], chunk):
        best = torch.full((min(chunk, f.shape[0] - i),), -1.0)
        for j in range(0, bank.shape[0], 32768):
            best = torch.maximum(best, (f[i:i + chunk] @ bank[j:j + 32768].T).max(dim=1).values)
        out[i:i + chunk] = 1 - best
    return out.numpy()


def to_map(d, grid, sigma=2.0, out=512):
    m = d.reshape(grid).astype(np.float32)
    m = cv2.resize(m, (out, out), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(m, (0, 0), sigma * out / 256)


def boxes_from_map(m, thr, min_frac=0.0005, max_boxes=5):
    b = (m >= thr).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    H, W = m.shape
    cand = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < min_frac * H * W:
            continue
        cand.append((float(m[lab == i].max()), [x / W, y / H, (x + w) / W, (y + h) / H]))
    cand.sort(key=lambda t: -t[0])
    return [c[1] for c in cand[:max_boxes]]


def augment(rgb):
    """Rotations / flips of a reference: handheld parts arrive in any orientation."""
    yield rgb
    for k in (1, 2, 3):
        yield np.ascontiguousarray(np.rot90(rgb, k))
    yield np.ascontiguousarray(rgb[:, ::-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True, help="folder for prediction jsonl files")
    ap.add_argument("--model", default="facebook/dinov2-small")
    ap.add_argument("--side", type=int, default=448)
    ap.add_argument("--tile", type=int, default=0, help="tiles across the short side (0 = no tiling)")
    ap.add_argument("--n-ref", type=int, default=4)
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--rel", type=float, default=0.5, help="peak rule: keep pixels >= rel*max")
    ap.add_argument("--q", type=float, default=0.999, help="calibrated rule: quantile of good-reference scores")
    ap.add_argument("--margin", type=float, default=1.1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    items = [json.loads(l) for l in open(a.manifest) if l.strip()][: a.limit]
    fz = Featurizer(a.model, a.side, a.tile)
    tag = a.tag or f"dino_{a.model.split('-')[-1]}_{a.side}{'_t'+str(a.tile) if a.tile else ''}_k{a.n_ref}{'' if a.no_aug else '_aug'}"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    f_cal = open(out / f"{tag}_calibrated.jsonl", "w")
    f_peak = open(out / f"{tag}_peak.jsonl", "w")
    maps_dir = out / f"{tag}_maps"; maps_dir.mkdir(exist_ok=True)

    banks, thr = {}, {}
    t0 = time.time()
    for i, it in enumerate(items):
        key = (it["category"], tuple(it["refs"][: a.n_ref]))
        if key not in banks:
            feats = []
            for r in it["refs"][: a.n_ref]:
                rgb = fz.load(r)
                feats.append([fz(x)[0] for x in ([rgb] if a.no_aug else augment(rgb))])
            banks[key] = torch.cat([f for fs in feats for f in fs])
            # leave-one-out on the references: how far are good patches from other good images?
            scores = []
            for j, fs in enumerate(feats):
                others = torch.cat([f for k, g in enumerate(feats) if k != j for f in g]) if len(feats) > 1 else banks[key]
                rgb = fz.load(it["refs"][j]); f, grid = fz(rgb)
                scores.append(to_map(nn_dist(f, others), grid))
            thr[key] = float(np.quantile(np.stack(scores), a.q)) * a.margin
        f, grid = fz(fz.load(it["image"]))
        m = to_map(nn_dist(f, banks[key]), grid)
        np.save(maps_dir / (it["id"].replace("/", "__") + ".npy"), m.astype(np.float16))
        cal = boxes_from_map(m, thr[key])
        peak = boxes_from_map(m, a.rel * m.max(), max_boxes=1)
        f_cal.write(json.dumps({"id": it["id"], "boxes": cal}) + "\n")
        f_peak.write(json.dumps({"id": it["id"], "boxes": peak}) + "\n")
        if (i + 1) % 25 == 0:
            print(f"{i+1}/{len(items)}  {(time.time()-t0)/(i+1):.2f}s/img", flush=True)
    f_cal.close(); f_peak.close()
    print(f"done: {out/(tag+'_calibrated.jsonl')}, {out/(tag+'_peak.jsonl')}")


if __name__ == "__main__":
    main()
