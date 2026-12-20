"""Score remove_marks.py on the test set from marks_make_test.py (ink found, false marks, fill quality, circles found).

    python bench/marks_eval.py bench_work/marks_test bench_work/marks_test/clean
"""
import json, sys, cv2, numpy as np
from pathlib import Path
T = Path(sys.argv[1]); C = Path(sys.argv[2])
meta = json.load(open(T/"meta.json")); recs = {json.loads(l)["image_name"]: json.loads(l) for l in open(C/"marks.jsonl")}
tot = []
for m in meta:
    r = recs[m["name"]]; ink = cv2.imread(str(T/"truth"/m["name"].replace(".jpg","_ink.png")), 0) > 60
    mask = cv2.imread(r["mask"], 0) > 0
    orig = cv2.imread(m["orig"]).astype(float); cl = cv2.imread(r["cleaned"]).astype(float); marked = cv2.imread(str(T/"marked"/m["name"])).astype(float)
    rec = (mask & ink).sum() / max(1, ink.sum())
    near = cv2.dilate(ink.astype(np.uint8), np.ones((15,15),np.uint8)) > 0
    fp = (mask & ~near).sum() / mask.size
    def psnr(a, b, sel): 
        e = ((a[sel]-b[sel])**2).mean(); return 10*np.log10(255**2/max(e,1e-9))
    outside_same = np.abs(cl[~mask] - marked[~mask]).max() if (~mask).any() else 0
    gx0, gy0, gx1, gy1 = m["gt"][0]; gc = ((gx0+gx1)/2, (gy0+gy1)/2)
    hit = any(l["inner"][0] <= gc[0] <= l["inner"][2] and l["inner"][1] <= gc[1] <= l["inner"][3] for l in r["loops"])
    tot.append((rec, fp, psnr(orig, cl, ink), psnr(orig, marked, ink), hit, outside_same))
    print(f'{m["name"]:26s} ink-recall {rec:.2f} false-mask {100*fp:.2f}%  PSNR(ink area) cleaned {psnr(orig,cl,ink):5.1f} marked {psnr(orig,marked,ink):5.1f}  loops {len(r["loops"])} hit {hit} outside-diff {outside_same:.0f}')
a = np.array([t[:5] for t in tot], float)
print(f"MEAN ink-recall {a[:,0].mean():.2f}  false-mask {100*a[:,1].mean():.3f}%  PSNR cleaned {a[:,2].mean():.1f} vs marked {a[:,3].mean():.1f}  loop hit {a[:,4].mean():.2f}")
