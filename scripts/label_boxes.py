"""Step 5: draw reference ("ground truth") boxes around real defects.

Mouse: drag to draw a box around each defect. Draw it as tight as you can.
Keys:
  n or Enter = save this image's boxes and go to the next (needs at least one box)
  x = no visible defect in this image        ?  = unsure / can't tell from the photo
  u = undo last box     z = then drag to ZOOM into a region     r = reset zoom
  s = skip without saving     p = show/hide the AI's boxes (off by default, to avoid bias)
  q = quit (progress is saved; run again to resume)

    python scripts/label_boxes.py --triage work/triage.csv --annotator A --sample 250
    python scripts/label_boxes.py --images path/to/folder --annotator B --sample 250

Use the same --sample and --seed for two people to get the same images, then compare
them with evaluate_boxes.py (that agreement is the realistic ceiling for any model).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import find_images, read_image  # noqa: E402

WIN = "label boxes  (drag=box n=next x=no-defect ?=unsure u=undo z=zoom r=reset s=skip p=AI q=quit)"
MAX_W, MAX_H = 1400, 850


class Labeler:
    def __init__(self, img, ai_boxes):
        self.img = img
        self.h, self.w = img.shape[:2]
        self.view = [0, 0, self.w, self.h]  # region of the original image on screen
        self.boxes: list[list[int]] = []     # original-pixel boxes
        self.ai = ai_boxes                   # normalised boxes
        self.show_ai = False
        self.zoom_mode = False
        self.drag = None
        self.cur = None
        self.msg = ""

    def scale(self):
        vw, vh = self.view[2] - self.view[0], self.view[3] - self.view[1]
        return min(MAX_W / vw, MAX_H / vh)

    def to_orig(self, x, y):
        s = self.scale()
        ox = self.view[0] + x / s
        oy = self.view[1] + y / s
        return int(round(min(max(ox, 0), self.w))), int(round(min(max(oy, 0), self.h)))

    def to_disp(self, ox, oy):
        s = self.scale()
        return int((ox - self.view[0]) * s), int((oy - self.view[1]) * s)

    def on_mouse(self, event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag = self.to_orig(x, y)
            self.cur = None
        elif event == cv2.EVENT_MOUSEMOVE and self.drag:
            self.cur = self.to_orig(x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drag:
            p0, p1 = self.drag, self.to_orig(x, y)
            self.drag, self.cur = None, None
            x0, x1 = sorted((p0[0], p1[0]))
            y0, y1 = sorted((p0[1], p1[1]))
            if x1 - x0 < 2 or y1 - y0 < 2:
                return
            if self.zoom_mode:
                self.view = [x0, y0, x1, y1]
                self.zoom_mode = False
            else:
                self.boxes.append([x0, y0, x1, y1])

    def render(self, header):
        x0, y0, x1, y1 = self.view
        crop = self.img[y0:y1, x0:x1]
        s = self.scale()
        disp = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))),
                          interpolation=cv2.INTER_NEAREST if s > 2 else cv2.INTER_AREA)
        if self.show_ai:
            for b in self.ai:
                a = self.to_disp(b[0] * self.w, b[1] * self.h)
                c = self.to_disp(b[2] * self.w, b[3] * self.h)
                cv2.rectangle(disp, a, c, (0, 0, 255), 1)
        for b in self.boxes:
            cv2.rectangle(disp, self.to_disp(b[0], b[1]), self.to_disp(b[2], b[3]), (0, 255, 0), 2)
        if self.drag and self.cur:
            col = (255, 200, 0) if self.zoom_mode else (0, 255, 0)
            cv2.rectangle(disp, self.to_disp(*self.drag), self.to_disp(*self.cur), col, 1)
        bar = f"{header} | boxes {len(self.boxes)}" + (" | ZOOM: drag a region" if self.zoom_mode else "")
        if self.view != [0, 0, self.w, self.h]:
            bar += " | zoomed (r=reset)"
        if self.msg:
            bar += f" | {self.msg}"
        cv2.rectangle(disp, (0, 0), (disp.shape[1], 24), (0, 0, 0), -1)
        cv2.putText(disp, bar, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return disp


def load_ai(pred_path):
    if not pred_path:
        return {}
    df = pd.read_csv(pred_path)
    if "box_info" in df:
        df = df[df["box_info"] != "missing"]  # results with no saved boxes can't be scored
    out = {}
    for _, g in df.groupby("row_id"):  # later rows overwrite earlier ones for the same image
        name = str(g["image_name"].iloc[0]).strip().lower()
        out[name] = g.dropna(subset=["x0"])[["x0", "y0", "x1", "y1"]].values.tolist() if "x0" in g else []
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--triage", help="triage.csv: uses only images marked 'keep'")
    src.add_argument("--images", nargs="+", help="image folders")
    ap.add_argument("--annotator", required=True, help="short id, e.g. A or B (no real names needed)")
    ap.add_argument("--out-dir", default="work/labels")
    ap.add_argument("--sample", type=int, default=0, help="label a random subset of this size (0 = all)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pred", help="predictions.csv, enables the p key to show AI boxes")
    ap.add_argument("--only-with-pred", action="store_true",
                    help="label only images that have an AI result in --pred (so every label can be scored)")
    ap.add_argument("--ignore-exif", action="store_true")
    args = ap.parse_args()

    if args.triage:
        t = pd.read_csv(args.triage)
        paths = sorted(Path(p) for p in t.loc[t["decision"] == "keep", "path"])
    else:
        paths = find_images(args.images)
    ai = load_ai(args.pred)
    if args.only_with_pred:
        if not ai:
            sys.exit("--only-with-pred needs --pred work/predictions.csv")
        before = len(paths)
        paths = [p for p in paths if p.name.lower() in ai]
        print(f"{len(paths)} of {before} kept images have an AI result.")
    random.Random(args.seed).shuffle(paths)
    if args.sample:
        paths = paths[: args.sample]

    out = Path(args.out_dir) / f"labels_{args.annotator}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["path"])
    todo = [p for p in paths if str(p) not in done]
    print(f"{len(done)} already labelled, {len(todo)} to go -> {out}")

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    with out.open("a", encoding="utf-8") as f:
        for k, p in enumerate(todo):
            img = read_image(p, ignore_exif=args.ignore_exif)
            if img is None:
                continue
            L = Labeler(img, ai.get(p.name.lower(), []))
            cv2.setMouseCallback(WIN, L.on_mouse)
            status = None
            while status is None:
                cv2.imshow(WIN, L.render(f"{k + 1}/{len(todo)} {p.name}"))
                key = cv2.waitKey(20) & 0xFF
                if key == 255:
                    continue
                L.msg = ""
                if key in (ord("n"), 13):
                    if L.boxes:
                        status = "boxed"
                    else:
                        L.msg = "no boxes: draw one, or press x (no defect) / ? (unsure)"
                elif key == ord("x"):
                    status = "no_defect"
                elif key == ord("?"):
                    status = "unsure"
                elif key == ord("s"):
                    status = "skip"
                elif key == ord("u") and L.boxes:
                    L.boxes.pop()
                elif key == ord("z"):
                    L.zoom_mode = True
                elif key == ord("r"):
                    L.view = [0, 0, L.w, L.h]
                elif key == ord("p"):
                    L.show_ai = not L.show_ai
                elif key == ord("q"):
                    status = "quit"
            if status == "quit":
                break
            if status == "skip":
                continue
            rec = {"path": str(p), "file": p.name, "width": L.w, "height": L.h, "status": status,
                   "boxes": L.boxes if status == "boxed" else [], "annotator": args.annotator,
                   "time": datetime.now().isoformat(timespec="seconds")}
            f.write(json.dumps(rec) + "\n")
            f.flush()
    cv2.destroyAllWindows()
    lines = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines() if x.strip()]
    print("\n=== SUMMARY (counts only; safe to share) ===")
    print(pd.Series([r["status"] for r in lines]).value_counts().to_string())
    print(f"boxes drawn: {sum(len(r['boxes']) for r in lines)}")


if __name__ == "__main__":
    main()
