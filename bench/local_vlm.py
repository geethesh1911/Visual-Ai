"""Defect boxes from a local open VLM (Qwen3-VL, Apache 2.0) - a stand-in for the
production VLM when no API is available, and a candidate model in its own right.

Qwen3-VL returns boxes as integers 0-1000 relative to the image ("bbox_2d").

    python bench/local_vlm.py --manifest bench_work/visa_pcb.jsonl --out bench_work/preds_pcb/qwen3vl2b.jsonl --limit 40 --only-defective
"""
import argparse
import json
import re
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

PROMPT = ("This is a photo of an industrial part being inspected for surface defects. "
          "Locate every defect (scratch, dent, crack, contamination, missing or damaged feature). "
          "Draw one tight box per separate defect, not around the whole part. "
          'Output JSON only: [{"bbox_2d": [x1, y1, x2, y2], "label": "defect type"}, ...] '
          "or [] if there is no defect.")
PROMPT_REF = ("The first image shows a GOOD part. The second image shows the same kind of part, to be inspected. "
              "Locate every defect in the SECOND image (anything that differs from the good part in a way that is damage). "
              "Draw one tight box per separate defect, not around the whole part. "
              'Output JSON only: [{"bbox_2d": [x1, y1, x2, y2], "label": "defect type"}, ...] '
              "or [] if there is no defect.")


def parse(txt):
    boxes = []
    for m in re.finditer(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", txt):
        boxes.append([float(v) / 1000 for v in m.groups()])
    return boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--max-pixels", type=int, default=1024 * 32 * 32)
    ap.add_argument("--ref", action="store_true", help="also show one good reference image")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--only-defective", action="store_true")
    ap.add_argument("--4bit", dest="four_bit", action="store_true", help="load in 4-bit (bitsandbytes, GPU only)")
    a = ap.parse_args()
    items = [json.loads(l) for l in open(a.manifest) if l.strip()]
    if a.only_defective:
        items = [i for i in items if i["label"] == "anomaly"]
    items = items[: a.limit]
    proc = AutoProcessor.from_pretrained(a.model)
    proc.image_processor.max_pixels = a.max_pixels
    proc.image_processor.size = {"longest_edge": a.max_pixels, "shortest_edge": 64 * 32 * 32}
    if torch.cuda.is_available():
        kw = dict(dtype=torch.bfloat16, device_map="cuda")
        if a.four_bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.bfloat16)
    else:
        kw = dict(dtype=torch.float32)
    model = AutoModelForImageTextToText.from_pretrained(a.model, **kw).eval()
    done = {json.loads(l)["id"] for l in open(a.out)} if Path(a.out).exists() else set()
    t0, n = time.time(), 0
    with open(a.out, "a") as f:
        for it in items:
            if it["id"] in done:
                continue
            content = []
            if a.ref:
                content.append({"type": "image", "image": Image.open(it["refs"][0]).convert("RGB")})
            content.append({"type": "image", "image": Image.open(it["image"]).convert("RGB")})
            content.append({"type": "text", "text": PROMPT_REF if a.ref else PROMPT})
            msgs = [{"role": "user", "content": content}]
            inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(**inp, max_new_tokens=300, do_sample=False)
            txt = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            boxes = parse(txt)
            f.write(json.dumps({"id": it["id"], "boxes": boxes, "raw": txt}) + "\n"); f.flush()
            n += 1
            print(f"{n} {it['id']} boxes={len(boxes)} tokens_in={inp['input_ids'].shape[1]} {(time.time()-t0)/n:.1f}s/img", flush=True)


if __name__ == "__main__":
    main()
