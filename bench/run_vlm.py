"""Ask a vision-language model for defect boxes on a benchmark manifest.

Works with any OpenAI-compatible chat endpoint (Databricks serving endpoints,
OpenAI, vLLM, ...). Configure with environment variables, never in code:
    VLM_BASE_URL   e.g. https://<workspace-host>/serving-endpoints
    VLM_API_KEY    the token (Databricks: a personal access token)
    VLM_MODEL      endpoint / model name, e.g. databricks-gpt-5-2

Variants (--variant):
  app        test image + good reference images, boxes as 0-1 floats (like the app)
  noref      test image only
  int1000    like app, but integer coordinates 0-1000
  grid       like app, with a labelled 10x10 grid drawn on the test image
  zoom       app, then a second call per box on a crop around it to tighten it
  yx1000     like app, in Gemini's native box format [ymin, xmin, ymax, xmax] 0-1000
  tiles      no reference; the image is cut into overlapping square tiles along its long
             side, each tile is asked separately, boxes are mapped back (more pixels per defect)
  select     candidate boxes from the anomaly map (--candidates jsonl) are drawn
             and numbered on the image; the model only picks the real defects.
             Boxes then come from the candidates (pixel-precise), not from the model.

    python bench/run_vlm.py --manifest bench_work/sheet_metal.jsonl --variant app --out bench_work/preds_sm/gpt52_app.jsonl --limit 40
"""
import argparse
import base64
import json
import os
import re
import time
from pathlib import Path

import cv2
import numpy as np
import requests

SYSTEM = ("You are an industrial visual inspection assistant. You locate surface defects "
          "(scratches, dents, pits, cracks, contamination, missing or damaged features) precisely.")

FMT_FLOAT = ('Answer with JSON only: {"defect": true|false, "boxes": [[x0, y0, x1, y1], ...]} '
             "where coordinates are fractions of the TARGET image width/height (0 = left/top, 1 = right/bottom). "
             "Draw one tight box around each separate defect; do not box the whole part. "
             "If there is no defect, return an empty list.")
FMT_INT = ('Answer with JSON only: {"defect": true|false, "boxes": [[x0, y0, x1, y1], ...]} '
           "where coordinates are integers from 0 to 1000 relative to the TARGET image width/height "
           "(0 = left/top, 1000 = right/bottom). Draw one tight box around each separate defect; "
           "do not box the whole part. If there is no defect, return an empty list.")

FMT_YX = ('Answer with JSON only: a list [{"box_2d": [ymin, xmin, ymax, xmax], "label": "defect type"}, ...] '
          "with integer coordinates 0-1000 relative to the TARGET image. One tight box per separate defect; "
          "do not box the whole part. Return [] if there is no defect.")

SCHEMA = {"type": "json_schema", "json_schema": {"name": "boxes", "strict": True, "schema": {
    "type": "object", "additionalProperties": False, "required": ["defect", "boxes"],
    "properties": {"defect": {"type": "boolean"},
                   "boxes": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}}}}}}


def enc(img, max_side):
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def draw_grid(img, n=10):
    img = img.copy(); h, w = img.shape[:2]
    t = max(1, round(min(h, w) / 400))
    for i in range(1, n):
        x, y = round(w * i / n), round(h * i / n)
        cv2.line(img, (x, 0), (x, h), (0, 255, 255), t)
        cv2.line(img, (0, y), (w, y), (0, 255, 255), t)
        cv2.putText(img, f"{i/n:.1f}", (x + 3, 14 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * t, (0, 255, 255), t)
        cv2.putText(img, f"{i/n:.1f}", (3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * t, (0, 255, 255), t)
    return img


def draw_candidates(img, boxes):
    img = img.copy(); h, w = img.shape[:2]
    t = max(2, round(min(h, w) / 300))
    for k, b in enumerate(boxes, 1):
        x0, y0, x1, y1 = int(b[0] * w), int(b[1] * h), int(b[2] * w), int(b[3] * h)
        pad = 2 * t
        cv2.rectangle(img, (x0 - pad, y0 - pad), (x1 + pad, y1 + pad), (0, 0, 255), t)
        cv2.putText(img, str(k), (x0, max(12 * t, y0 - 2 * pad)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * t, (0, 0, 255), t)
    return img


class Client:
    def __init__(self, args):
        self.url = os.environ["VLM_BASE_URL"].rstrip("/") + "/chat/completions"
        self.key = os.environ.get("VLM_API_KEY", "dummy")
        self.model = os.environ["VLM_MODEL"]
        self.a = args

    def ask(self, content, schema=True):
        body = {"model": self.model, "messages": [{"role": "system", "content": SYSTEM},
                                                  {"role": "user", "content": content}],
                "max_completion_tokens": self.a.max_tokens}
        if self.a.reasoning:
            body["reasoning_effort"] = self.a.reasoning
        if schema and not self.a.no_schema:
            body["response_format"] = SCHEMA
        for attempt in range(4):
            if self.a.min_interval:
                time.sleep(self.a.min_interval)  # free-tier rate limits
            r = requests.post(self.url, headers={"Authorization": f"Bearer {self.key}"}, json=body, timeout=300)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(5 * 2 ** attempt); continue
            if r.status_code == 400 and "response_format" in body and "response_format" in r.text:
                body.pop("response_format"); continue  # endpoint does not support schemas
            r.raise_for_status()
            j = r.json()
            msg = j["choices"][0]["message"]["content"]
            if isinstance(msg, list):  # some endpoints return content parts
                msg = "".join(p.get("text", "") for p in msg if isinstance(p, dict))
            return msg, j.get("usage", {})
        r.raise_for_status()

    def image(self, img):
        part = {"type": "image_url", "image_url": {"url": enc(img, self.a.max_side)}}
        if self.a.detail:
            part["image_url"]["detail"] = self.a.detail
        return part


def parse(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        j = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return j


def to_norm(boxes, scale):
    out = []
    for b in boxes or []:
        if isinstance(b, (list, tuple)) and len(b) >= 4:
            try:
                out.append([float(v) / scale for v in b[:4]])
            except (TypeError, ValueError):
                pass
    return out


def run_item(cl, it, a, cands):
    img = cv2.imread(it["image"])
    refs = [cv2.imread(r) for r in it["refs"][: a.n_ref]] if a.variant != "noref" else []
    fmt, scale = (FMT_INT, 1000.0) if a.variant == "int1000" else (FMT_FLOAT, 1.0)
    if a.variant == "yx1000":
        fmt = FMT_YX
    target = draw_grid(img) if a.variant == "grid" else img
    content = []
    if refs:
        content.append({"type": "text", "text": f"The first {len(refs)} image(s) show GOOD parts of the same type, for reference only."})
        content += [cl.image(r) for r in refs]
    if a.variant == "tiles":
        h, w = img.shape[:2]
        side = min(h, w)
        n = max(1, int(np.ceil((max(h, w) / side - 0.15) / 0.85)))
        step = (max(h, w) - side) / max(1, n - 1) if n > 1 else 0
        boxes, raws = [], []
        for k in range(n):
            o = int(round(k * step))
            crop = img[:, o:o + side] if w >= h else img[o:o + side, :]
            c2 = [{"type": "text", "text": "TARGET image (a section of a larger part):"}, cl.image(crop),
                  {"type": "text", "text": "Find every defect on the TARGET image. " + FMT_FLOAT}]
            t2, _ = cl.ask(c2)
            raws.append(t2)
            j2 = parse(t2)
            for q in (to_norm(j2.get("boxes"), 1.0) if j2 else []):
                if w >= h:
                    boxes.append([(o + q[0] * side) / w, q[1], (o + q[2] * side) / w, q[3]])
                else:
                    boxes.append([q[0], (o + q[1] * side) / h, q[2], (o + q[3] * side) / h])
        return {"boxes": boxes, "raw": " || ".join(r or "" for r in raws)}
    if a.variant == "select":
        cb = cands.get(it["id"], [])
        if not cb:
            return {"boxes": [], "raw": "no candidates"}
        content.append({"type": "text", "text": "TARGET image. Red numbered boxes mark regions that differ from the good parts. "
                        "Some are real defects, some are harmless (reflections, texture, dust, normal features)."})
        content.append(cl.image(draw_candidates(img, cb)))
        content.append({"type": "text", "text": 'Answer with JSON only: {"defect": true|false, "real": [numbers of the boxes that are real defects]}'})
        txt, use = cl.ask(content, schema=False)
        j = parse(txt) or {}
        keep = [int(k) for k in j.get("real", []) if str(k).isdigit() and 1 <= int(k) <= len(cb)]
        return {"boxes": [cb[k - 1] for k in keep], "raw": txt, "usage": use}
    content.append({"type": "text", "text": "TARGET image" + (" (yellow grid lines are labelled with their 0-1 position)" if a.variant == "grid" else "") + ":"})
    content.append(cl.image(target))
    content.append({"type": "text", "text": "Find every defect on the TARGET image. " + fmt})
    if a.variant == "yx1000":
        txt, use = cl.ask(content, schema=False)
        boxes = []
        for m in re.finditer(r'"box_2d"\s*:\s*\[([^\]]+)\]', txt or ""):
            v = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", m.group(1))][:4]
            if len(v) == 4:
                boxes.append([v[1] / 1000, v[0] / 1000, v[3] / 1000, v[2] / 1000])
        return {"boxes": boxes, "raw": txt, "usage": use}
    txt, use = cl.ask(content)
    j = parse(txt)
    boxes = to_norm(j.get("boxes"), scale) if j else []
    if a.variant == "zoom" and boxes:
        h, w = img.shape[:2]
        tight = []
        for b in boxes:
            # square crop (in pixels) twice the box size, at least 30% of the short side
            side = 2.0 * max((b[2] - b[0]) * w, (b[3] - b[1]) * h, 0.15 * min(w, h))
            cx, cy = (b[0] + b[2]) / 2 * w, (b[1] + b[3]) / 2 * h
            X0, X1 = max(0.0, (cx - side / 2) / w), min(1.0, (cx + side / 2) / w)
            Y0, Y1 = max(0.0, (cy - side / 2) / h), min(1.0, (cy + side / 2) / h)
            crop = img[int(Y0 * h):int(Y1 * h), int(X0 * w):int(X1 * w)]
            if crop.size == 0:
                tight.append(b); continue
            c2 = [{"type": "text", "text": "This is a zoomed-in crop of a part that contains a defect. "
                   "Box the defect tightly in THIS crop. " + FMT_FLOAT}, cl.image(crop)]
            t2, _ = cl.ask(c2)
            j2 = parse(t2)
            bb = to_norm(j2.get("boxes"), 1.0) if j2 else []
            if bb:
                for q in bb:
                    tight.append([X0 + q[0] * (X1 - X0), Y0 + q[1] * (Y1 - Y0), X0 + q[2] * (X1 - X0), Y0 + q[3] * (Y1 - Y0)])
            else:
                tight.append(b)
        boxes = tight
    return {"boxes": boxes, "raw": txt, "usage": use}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--variant", default="app", choices=["app", "noref", "int1000", "yx1000", "grid", "zoom", "tiles", "select"])
    ap.add_argument("--candidates", help="jsonl of candidate boxes for --variant select")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-ref", type=int, default=1)
    ap.add_argument("--max-side", type=int, default=2048, help="downscale images so the long side is at most this")
    ap.add_argument("--detail", choices=["low", "high", "original", "auto"], help="OpenAI image detail level, if the endpoint passes it")
    ap.add_argument("--reasoning", help="reasoning_effort, e.g. none / low / medium / high")
    ap.add_argument("--max-tokens", type=int, default=4000)
    ap.add_argument("--no-schema", action="store_true")
    ap.add_argument("--stop-after-429", type=int, default=4, help="stop after this many rate-limit errors in a row")
    ap.add_argument("--min-interval", type=float, default=0, help="seconds to wait before each call")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--only-defective", action="store_true", help="box accuracy only: skip good images")
    a = ap.parse_args()
    items = [json.loads(l) for l in open(a.manifest) if l.strip()]
    if a.only_defective:
        items = [i for i in items if i["label"] == "anomaly"]
    items = items[: a.limit]
    cands = {}
    if a.candidates:
        for l in open(a.candidates):
            p = json.loads(l); cands[p["id"]] = p.get("boxes", [])
    done = set()
    if Path(a.out).exists():  # resume: keep successful rows, retry failed ones
        ok = [l for l in open(a.out) if l.strip() and "error" not in json.loads(l)]
        open(a.out, "w").writelines(ok)
        done = {json.loads(l)["id"] for l in ok}
    cl = Client(a)
    streak = 0
    with open(a.out, "a") as f:
        for i, it in enumerate(items):
            if it["id"] in done:
                continue
            try:
                r = run_item(cl, it, a, cands)
                streak = 0
            except Exception as e:  # keep going; failed calls are scored as no box
                r = {"boxes": [], "error": str(e)[:300]}
                streak = streak + 1 if "429" in str(e) else 0
            f.write(json.dumps({"id": it["id"], **r}) + "\n"); f.flush()
            if streak >= a.stop_after_429:
                print(f"stopping: {streak} rate-limit errors in a row (quota). Re-run later to resume.", flush=True)
                break
            print(f"{i+1}/{len(items)} {it['id']} boxes={len(r['boxes'])}{' ERROR '+r['error'][:80] if 'error' in r else ''}", flush=True)


if __name__ == "__main__":
    main()
