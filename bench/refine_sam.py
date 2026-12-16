"""Tighten boxes with SAM (box prompt -> mask -> tight box).

Tiny defects vanish when SAM sees the whole image at 1024 px, so each box is
cropped first (box enlarged by CTX, at least MIN_CROP of the image side) and SAM
runs on the crop at full resolution.

Guard rails, because SAM happily segments the whole part instead of the defect:
  - keep SAM's box only if its mask covers <= MAX_KEEP of the prompt box
    and the mask is not empty; otherwise keep the original box.

    python bench/refine_sam.py --manifest bench_work/sheet_metal.jsonl --pred bench_work/preds_sm/loose_x2.jsonl
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import SamModel, SamProcessor

CTX = 0.5
MIN_CROP = 0.08
MAX_KEEP = 0.9


class Refiner:
    def __init__(self, name="facebook/sam-vit-base"):
        self.proc = SamProcessor.from_pretrained(name)
        self.model = SamModel.from_pretrained(name).eval()

    @torch.no_grad()
    def refine(self, rgb, box, mode="score"):
        H, W = rgb.shape[:2]
        x0, y0, x1, y1 = box[0] * W, box[1] * H, box[2] * W, box[3] * H
        bw, bh = x1 - x0, y1 - y0
        cw = max(bw * (1 + 2 * CTX), MIN_CROP * W); ch = max(bh * (1 + 2 * CTX), MIN_CROP * H)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        X0, Y0 = int(max(0, cx - cw / 2)), int(max(0, cy - ch / 2))
        X1, Y1 = int(min(W, cx + cw / 2)), int(min(H, cy + ch / 2))
        crop = rgb[Y0:Y1, X0:X1]
        if crop.size == 0:
            return box, None
        pb = [[[x0 - X0, y0 - Y0, x1 - X0, y1 - Y0]]]
        inp = self.proc(images=crop, input_boxes=pb, return_tensors="pt")
        out = self.model(**inp, multimask_output=True)
        masks = self.proc.image_processor.post_process_masks(
            out.pred_masks, inp["original_sizes"], inp["reshaped_input_sizes"])[0][0].numpy()  # (3,h,w)
        scores = out.iou_scores[0, 0].numpy()
        box_area = max(bw * bh, 1)
        best = None
        order = np.argsort(-scores) if mode == "score" else np.argsort([m.sum() for m in masks])
        for k in order:
            m = masks[k]
            a = m.sum()
            if a == 0 or a > MAX_KEEP * box_area:
                continue
            ys, xs = np.nonzero(m)
            best = [(xs.min() + X0) / W, (ys.min() + Y0) / H, (xs.max() + 1 + X0) / W, (ys.max() + 1 + Y0) / H]
            break
        return (best or box), float(scores.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--model", default="facebook/sam-vit-base")
    ap.add_argument("--mode", choices=["score", "smallest"], default="score")
    ap.add_argument("--out")
    ap.add_argument("--only-defective", action="store_true", help="skip good images (saves time)")
    ap.add_argument("--limit", type=int, help="refine only the first N images (score with the same subset)")
    a = ap.parse_args()
    items = {json.loads(l)["id"]: json.loads(l) for l in open(a.manifest) if l.strip()}
    preds = [json.loads(l) for l in open(a.pred) if l.strip()]
    if a.only_defective:
        preds = [p for p in preds if items.get(p["id"], {}).get("label") == "anomaly"]
    preds = preds[: a.limit]
    out = a.out or str(Path(a.pred).with_name(Path(a.pred).stem + f"+sam_{a.mode}.jsonl"))
    R = Refiner(a.model)
    changed = 0
    with open(out, "w") as f:
        for i, p in enumerate(preds):
            it = items.get(p["id"])
            boxes = p.get("boxes") or []
            if it is None or not boxes or (a.only_defective and it["label"] != "anomaly"):
                f.write(json.dumps(p) + "\n"); continue
            rgb = cv2.cvtColor(cv2.imread(it["image"]), cv2.COLOR_BGR2RGB)
            nb = []
            for b in boxes:
                r, _ = R.refine(rgb, b, a.mode)
                changed += r is not b
                nb.append(r)
            f.write(json.dumps({**p, "boxes": nb}) + "\n"); f.flush()
            if (i + 1) % 20 == 0:
                print(f"{i+1}/{len(preds)}", flush=True)
    print(f"{changed} boxes changed -> {out}")


if __name__ == "__main__":
    main()
