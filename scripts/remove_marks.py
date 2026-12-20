"""Erase drawn marks (circles, boxes, arrows, text) from photos and fill the gap; keep where the circles were.

Marks are found by colour: a pen or drawing-app stroke is a thin line whose colour differs
from what is around it (machined metal is grey). Only thin coloured strokes count (a red glove or a blue table is thick, so it is left
alone), and so do small spots (rust, paint flecks: they may be the defect). Every pixel outside the found marks stays exactly as it was; only the mark pixels are
filled, by LaMa (an open-source inpainting model, downloaded once, ~200 MB, runs offline on
CPU or GPU) or by OpenCV's simpler filler with --method opencv.

Closed shapes (a circle or box drawn around something) are saved as "loop boxes": the area
the inspector marked. They are rough defect locations you did not have to draw yourself.

    # 1. clean every image in the folder (nothing is changed in the folder itself)
    python scripts/remove_marks.py --images work/set_aside --out work/cleaned
    # 2. look at each result and accept / reject / fix the mask by hand
    python scripts/remove_marks.py --out work/cleaned --review

Outputs in --out:
  <name>.png            cleaned image (PNG, so no extra JPEG loss)
  masks/<name>.png      the pixels that were filled (white)
  sheets/<name>.jpg     original with the found marks tinted | cleaned, loop boxes in green
  marks.jsonl           per image: loop boxes and all mark boxes, as 0-1 fractions [x0,y0,x1,y1]
  review.csv            your decisions from --review (accepted / rejected)

Review keys: y = accept, n = reject (fill is bad, or the marks cover the defect itself),
e = edit the mask (left mouse = add, right mouse = remove, [ ] = brush size, Enter = redo the
fill, Esc = cancel), u = undo last decision, q = quit (progress is saved).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import find_images, read_image, write_image  # noqa: E402

LAMA_URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
HUES = {"red": [(0, 10), (170, 180)], "orange": [(10, 20)], "yellow": [(20, 35)], "green": [(35, 85)],
        "cyan": [(85, 100)], "blue": [(100, 130)], "purple": [(130, 170)]}


# ---------------------------------------------------------------- finding the marks
def find_marks(img, colors=("all",), s_min=60, chroma_min=28, stroke_max=None, dark=False):
    """Return a mask (uint8 0/255) of thin strokes whose colour differs from their surroundings."""
    h, w = img.shape[:2]
    short = min(h, w)
    # local background: a median over a window much wider than a pen stroke (strokes vanish in it)
    f = min(1.0, 1024 / short)
    small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else img
    bg = cv2.resize(cv2.medianBlur(small, 25), (w, h), interpolation=cv2.INTER_LINEAR)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.int16)
    lbg = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).astype(np.int16)
    chroma_diff = np.sqrt(((lab[..., 1:] - lbg[..., 1:]) ** 2).sum(-1))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    own_chroma = np.sqrt(((lab[..., 1:] - 128) ** 2).sum(-1))  # grey = 0
    col = (chroma_diff >= chroma_min) & (own_chroma >= chroma_min) & (hsv[..., 1] >= s_min)
    if "all" not in colors:
        hue_ok = np.zeros_like(col)
        for c in colors:
            for lo, hi in HUES[c]:
                hue_ok |= (hsv[..., 0] >= lo) & (hsv[..., 0] < hi)
        col &= hue_ok
    if dark:  # black / dark marker: risky on metal (shadows, edges), so opt-in
        col |= (lab[..., 0] < lbg[..., 0] - 60) & (hsv[..., 1] < 80)
    m = col.astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    stroke_max = stroke_max or max(6, int(0.025 * short))
    min_area = max(20, int(2e-5 * h * w))
    min_len = max(12, int(0.03 * short))
    n, labl, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros_like(m)
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < min_area:
            continue
        if max(stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT]) < min_len:
            continue  # a small spot (rust, paint fleck): could be the defect itself, never erase it
        x, y, bw, bh, area = stats[k]
        comp = (labl[y:y + bh, x:x + bw] == k).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        perim = sum(cv2.arcLength(c, True) for c in cnts)
        if 2 * area / max(perim, 1) > stroke_max:  # mean width: thick coloured area = an object, not a pen stroke
            continue
        keep[y:y + bh, x:x + bw][comp > 0] = 255
    if keep.any():
        # second, looser pass right next to the strokes found: faint anti-aliased edges, JPEG colour bleed
        band = cv2.dilate(keep, np.ones((3, 3), np.uint8), iterations=max(3, short // 200))
        weak = (chroma_diff >= chroma_min / 2) | (lab[..., 0] < lbg[..., 0] - 25)
        keep |= ((band > 0) & weak).astype(np.uint8) * 255
    return keep


def loop_boxes(marks, min_frac=5e-4):
    """Closed shapes in the marks: returns list of dicts with inner (enclosed area) and outer boxes."""
    h, w = marks.shape
    k = max(3, int(0.012 * min(h, w))) | 1  # close small gaps in hand-drawn circles
    closed = cv2.morphologyEx(marks, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    cnts, hier = cv2.findContours(closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    if hier is None:
        return out
    for i, hrow in enumerate(hier[0]):
        parent = hrow[3]
        if parent < 0:
            continue  # outer contour; we want holes
        x, y, bw, bh = cv2.boundingRect(cnts[i])
        if bw * bh < min_frac * h * w:
            continue  # the hole of a letter like 'O'
        px, py, pw, ph = cv2.boundingRect(cnts[parent])
        out.append({"inner": [x / w, y / h, (x + bw) / w, (y + bh) / h],
                    "outer": [px / w, py / h, (px + pw) / w, (py + ph) / h]})
    return out


def mark_boxes(marks):
    h, w = marks.shape
    n, _, stats, _ = cv2.connectedComponentsWithStats(marks, 8)
    return [[s[0] / w, s[1] / h, (s[0] + s[2]) / w, (s[1] + s[3]) / h] for s in stats[1:]]


# ---------------------------------------------------------------- filling
class Lama:
    def __init__(self):
        import torch
        self.torch = torch
        path = os.environ.get("LAMA_MODEL") or str(Path.home() / ".cache" / "box-bench" / "big-lama.pt")
        if not Path(path).exists():
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            print(f"downloading the LaMa model (~200 MB) to {path} ...", flush=True)
            torch.hub.download_url_to_file(LAMA_URL, path)
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = torch.jit.load(path, map_location=self.dev).eval()

    def __call__(self, bgr, mask):
        t = self.torch
        h, w = mask.shape
        H, W = (h + 7) // 8 * 8, (w + 7) // 8 * 8
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        rgb = np.pad(rgb, ((0, H - h), (0, W - w), (0, 0)), mode="symmetric")
        mk = np.pad((mask > 0).astype(np.float32), ((0, H - h), (0, W - w)), mode="symmetric")
        rgb = rgb * (1 - mk[..., None])  # hide the marks from the model, or it copies their colour back
        x = t.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None].to(self.dev)
        m = t.from_numpy(mk)[None, None].to(self.dev)
        with t.inference_mode():
            y = self.model(x, m)[0].permute(1, 2, 0).float().cpu().numpy()
        y = np.clip(y[:h, :w] * 255, 0, 255).astype(np.uint8)
        return cv2.cvtColor(y, cv2.COLOR_RGB2BGR)


def fill(img, mask, method, lama=None, max_side=1024):
    """Fill mask pixels region by region (crops around each group of marks); other pixels untouched."""
    out = img.copy()
    h, w = mask.shape
    margin = max(48, int(0.04 * min(h, w)))
    groups = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=max(1, margin // 2))
    n, _, stats, _ = cv2.connectedComponentsWithStats(groups, 8)
    for s in stats[1:]:
        x0, y0 = max(0, s[0] - margin), max(0, s[1] - margin)
        x1, y1 = min(w, s[0] + s[2] + margin), min(h, s[1] + s[3] + margin)
        crop, cm = img[y0:y1, x0:x1], mask[y0:y1, x0:x1]
        if not cm.any():
            continue
        if method == "opencv":
            res = cv2.inpaint(crop, cm, 5, cv2.INPAINT_TELEA)
        else:
            f = min(1.0, max_side / max(crop.shape[:2]))
            if f < 1:
                small = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
                sm = (cv2.resize(cm, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8) * 255
                sm = cv2.dilate(sm, np.ones((3, 3), np.uint8))
                res = cv2.resize(lama(small, sm), (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_CUBIC)
            else:
                res = lama(crop, cm)
        sel = cm > 0
        out[y0:y1, x0:x1][sel] = res[sel]
    return out


def grow(marks, img_shape, halo=None):
    """Widen the marks a little so anti-aliased edges and JPEG colour bleed are filled too."""
    halo = halo or max(3, int(0.004 * min(img_shape[:2])))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * halo + 1, 2 * halo + 1))
    m = cv2.dilate(marks, k)
    # small gaps fully enclosed by marks (inside letters like O, between strokes) are filled too:
    # a few leftover ink pixels there would otherwise be spread back over the filled area
    cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is not None:
        small = [c for c, hr in zip(cnts, hier[0]) if hr[3] >= 0 and cv2.contourArea(c) < (8 * halo) ** 2]
        cv2.drawContours(m, small, -1, 255, -1)
    return m


def sheet(img, mask, cleaned, loops, width=1800):
    a = img.copy()
    tint = a.copy(); tint[mask > 0] = (255, 0, 255)
    a = cv2.addWeighted(a, 0.4, tint, 0.6, 0)
    b = cleaned.copy()
    h, w = img.shape[:2]
    t = max(2, int(0.004 * min(h, w)))
    for lb in loops:
        x0, y0, x1, y1 = lb["inner"]
        cv2.rectangle(b, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), (0, 200, 0), t)
    both = np.hstack([a, np.full((h, max(4, w // 100), 3), 255, np.uint8), b])
    f = min(1.0, width / both.shape[1])
    return cv2.resize(both, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else both


# ---------------------------------------------------------------- batch
def process(path, out, a, lama):
    img = read_image(path)
    if img is None:
        return None
    marks = find_marks(img, a.colors, a.s_min, a.chroma_min, a.stroke_max, a.dark)
    return finish(path, img, marks, out, a, lama)


def finish(path, img, marks, out, a, lama):
    mask = grow(marks, img.shape)
    cleaned = fill(img, mask, a.method, lama) if mask.any() else img.copy()
    loops = loop_boxes(marks)
    stem = Path(path).stem
    write_image(out / f"{stem}.png", cleaned)
    write_image(out / "masks" / f"{stem}.png", mask)
    write_image(out / "sheets" / f"{stem}.jpg", sheet(img, mask, cleaned, loops))
    return {"image_name": Path(path).name, "source": str(path), "cleaned": str(out / f"{stem}.png"),
            "mask": str(out / "masks" / f"{stem}.png"), "width": img.shape[1], "height": img.shape[0],
            "mark_pixels_frac": round(float((mask > 0).mean()), 5),
            "loops": loops, "mark_boxes": mark_boxes(marks)}


def load_records(out):
    p = out / "marks.jsonl"
    return {r["image_name"]: r for r in (json.loads(l) for l in open(p))} if p.exists() else {}


def save_records(out, recs):
    with open(out / "marks.jsonl", "w") as f:
        for r in recs.values():
            f.write(json.dumps(r) + "\n")


# ---------------------------------------------------------------- review
def edit_mask(img, mask):
    """Paint the mask by hand. Returns the new mask, or None if cancelled."""
    h, w = img.shape[:2]
    f = min(1.0, 1400 / w, 850 / h)
    view_base = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else img.copy()
    m = cv2.resize(mask, (view_base.shape[1], view_base.shape[0]), interpolation=cv2.INTER_NEAREST)
    st = {"r": 8, "down": 0}
    win = "edit mask: left add | right remove | [ ] brush | Enter apply | Esc cancel"

    def on_mouse(ev, x, y, flags, _):
        if ev in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            st["down"] = 1 if ev == cv2.EVENT_LBUTTONDOWN else 2
        elif ev in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            st["down"] = 0
        if st["down"]:
            cv2.circle(m, (x, y), st["r"], 255 if st["down"] == 1 else 0, -1)

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        v = view_base.copy(); v[m > 0] = (0.4 * v[m > 0] + 0.6 * np.array([255, 0, 255])).astype(np.uint8)
        cv2.imshow(win, v)
        k = cv2.waitKey(20) & 0xFF
        if k == 27:
            cv2.destroyWindow(win); return None
        if k in (13, 10):
            cv2.destroyWindow(win)
            return (cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8) * 255
        if k == ord("["): st["r"] = max(1, st["r"] - 2)
        if k == ord("]"): st["r"] += 2


def review(out, a, get_lama):
    recs = load_records(out)
    rp = out / "review.csv"
    dec = dict(pd.read_csv(rp).values) if rp.exists() else {}
    todo = [n for n in recs if n not in dec]
    hist = []
    print(f"{len(dec)} reviewed, {len(todo)} to go.")
    win = "review (y accept | n reject | e edit mask | u undo | q quit)"
    i = 0
    while i < len(todo):
        r = recs[todo[i]]
        s = read_image(Path(out) / "sheets" / (Path(r["cleaned"]).stem + ".jpg"))
        f = min(1.0, 1500 / s.shape[1], 880 / s.shape[0])
        cv2.imshow(win, cv2.resize(s, None, fx=f, fy=f) if f < 1 else s)
        k = cv2.waitKey(0) & 0xFF
        if k == ord("q"):
            break
        if k == ord("u") and hist:
            dec.pop(hist.pop(), None); i = max(0, i - 1)
        elif k in (ord("y"), ord("n")):
            dec[r["image_name"]] = "accepted" if k == ord("y") else "rejected"
            hist.append(r["image_name"]); i += 1
        elif k == ord("e"):
            img = read_image(r["source"])
            new = edit_mask(img, read_image(r["mask"])[..., 0])
            if new is not None:
                # the edited mask is final: no extra widening
                cleaned = fill(img, new, a.method, get_lama()) if new.any() else img.copy()
                loops = loop_boxes(new)
                write_image(r["cleaned"], cleaned); write_image(r["mask"], new)
                write_image(Path(out) / "sheets" / (Path(r["cleaned"]).stem + ".jpg"), sheet(img, new, cleaned, loops))
                r.update(loops=loops, mark_boxes=mark_boxes(new), mark_pixels_frac=round(float((new > 0).mean()), 5), edited=True)
                save_records(out, recs)
        pd.DataFrame({"image_name": list(dec), "decision": list(dec.values())}).to_csv(rp, index=False)
    cv2.destroyAllWindows()
    n_ok = sum(v == "accepted" for v in dec.values())
    print(f"accepted {n_ok}, rejected {len(dec) - n_ok}; saved to {rp}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", nargs="+", help="image files or folders (default: work/set_aside)")
    ap.add_argument("--out", default="work/cleaned")
    ap.add_argument("--review", action="store_true", help="step 2: look at the results and accept/reject/fix them")
    ap.add_argument("--method", choices=["lama", "opencv"], default="lama")
    ap.add_argument("--colors", nargs="+", default=["all"], choices=["all", *HUES],
                    help="only these mark colours (default: any strong colour)")
    ap.add_argument("--dark", action="store_true", help="also treat thin black/dark strokes as marks (check the results!)")
    ap.add_argument("--s-min", type=int, default=60, help="colour strength 0-255 a pixel needs to count as ink")
    ap.add_argument("--chroma-min", type=int, default=28,
                    help="how different in colour from its surroundings a pixel must be to count as ink (lower finds fainter marks)")
    ap.add_argument("--stroke-max", type=int, help="widest stroke in pixels (default 2.5%% of the short side)")
    ap.add_argument("--redo", action="store_true", help="process images that are already done again")
    a = ap.parse_args()

    out = Path(a.out)
    lama_holder = {}

    def get_lama():
        if a.method == "lama" and "m" not in lama_holder:
            lama_holder["m"] = Lama()
        return lama_holder.get("m")

    if a.review:
        review(out, a, get_lama)
        return
    paths = find_images(a.images or ["work/set_aside"])
    out.mkdir(parents=True, exist_ok=True)
    recs = load_records(out)
    todo = [p for p in paths if a.redo or p.name not in recs]
    print(f"{len(paths)} images, {len(todo)} to process -> {out}")
    for i, p in enumerate(todo):
        r = process(p, out, a, get_lama())
        if r is None:
            print(f"  could not read {p}"); continue
        recs[r["image_name"]] = r
        save_records(out, recs)
        print(f"{i + 1}/{len(todo)} {p.name}: marks {100 * r['mark_pixels_frac']:.2f}% of image, "
              f"{len(r['loops'])} closed shape(s)", flush=True)
    print(f"done. Now check them: python scripts/remove_marks.py --out {out} --review")


if __name__ == "__main__":
    main()
