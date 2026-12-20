"""Make mark-removal test images: public defect images + drawn circles, text and arrows, saved as JPEG.

    python bench/marks_make_test.py bench_work/mpdd.jsonl bench_work/marks_test
"""
import json, random, sys, cv2, numpy as np
from pathlib import Path
out = Path(sys.argv[2]); (out/"marked").mkdir(parents=True, exist_ok=True); (out/"truth").mkdir(exist_ok=True)
rng = random.Random(1)
items = [json.loads(l) for l in open(sys.argv[1])]
items = [i for i in items if i["label"] == "anomaly"]
rng.shuffle(items)
cats = {}
sel = []
for it in items:
    if cats.get(it["category"], 0) < 3:
        cats[it["category"]] = cats.get(it["category"], 0) + 1; sel.append(it)
meta = []
for k, it in enumerate(sel):
    img = cv2.imread(it["image"]); h, w = img.shape[:2]; s = min(h, w)
    ink = np.zeros((h, w), np.uint8)
    color = [(0, 0, 255), (0, 200, 0), (255, 60, 0), (0, 230, 255)][k % 4]
    x0, y0, x1, y1 = it["gt_boxes"][0]
    cx, cy = int((x0 + x1) / 2 * w), int((y0 + y1) / 2 * h)
    ax, ay = int((x1 - x0) / 2 * w * 1.6) + s // 30, int((y1 - y0) / 2 * h * 1.6) + s // 30
    th = max(2, s // rng.choice([150, 250, 400]))
    gap = rng.choice([0, 0, 25])  # some circles not fully closed
    for layer in (img, ink):
        c = color if layer is img else 255
        cv2.ellipse(layer, (cx, cy), (ax, ay), rng.uniform(0, 40), gap, 360, c, th, cv2.LINE_AA)
        if k % 2 == 0:
            cv2.putText(layer, "NOT OK", (int(0.05 * w), int(0.12 * h)), cv2.FONT_HERSHEY_SIMPLEX, s / 500, c, th, cv2.LINE_AA)
        if k % 3 == 0:
            cv2.arrowedLine(layer, (int(0.9 * w), int(0.9 * h)), (cx + ax, cy + ay), c, th, cv2.LINE_AA)
    name = f"t{k:02d}_{it['category']}.jpg"
    cv2.imwrite(str(out/"marked"/name), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    cv2.imwrite(str(out/"truth"/name.replace(".jpg", "_ink.png")), ink)
    meta.append({"name": name, "orig": it["image"], "gt": it["gt_boxes"], "category": it["category"]})
json.dump(meta, open(out/"meta.json", "w"))
print(len(meta), cats)
