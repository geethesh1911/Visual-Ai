"""Rate the AI's boxes one image at a time, with one key press each.

Two modes:

  --mode basic   (anyone can do this; no QA knowledge needed)
      o = every box is on the part itself
      b = at least one box is off the part (background, table, hand, label, empty space)
      j = image is not a usable product photo
      s = skip

  --mode qa      (for an inspector, or with an inspector on a call)
      g = good: tight around the real defect
      l = loose: on the real defect but much too big
      w = wrong place: there is a defect, but the box is not on it
      f = false alarm: there is no defect
      m = missed: a defect has no box (use together with others via a second pass if needed)
      s = skip

  u = undo, q = quit (progress saved; run again to resume)

    python scripts/rate_boxes.py --pred work/predictions.csv --images data/amc_mumbai data/pes_suzhou --triage work/triage.csv --mode basic
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import find_images, index_by_name, read_image  # noqa: E402

MODES = {
    "basic": {ord("o"): "on_part", ord("b"): "off_part", ord("j"): "junk_image", ord("s"): "skip"},
    "qa": {ord("g"): "good", ord("l"): "loose", ord("w"): "wrong_place", ord("f"): "false_alarm",
           ord("m"): "missed", ord("s"): "skip"},
}
HELP = {"basic": "o on part | b off part | j junk image | s skip | u undo | q quit",
        "qa": "g good | l loose | w wrong place | f false alarm | m missed | s skip | u undo | q quit"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--triage", help="triage.csv: only rate images you kept (keep or annotated)")
    ap.add_argument("--mode", choices=list(MODES), default="basic")
    ap.add_argument("--rater", default="me")
    ap.add_argument("--out-dir", default="work/ratings")
    ap.add_argument("--ignore-exif", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.pred)
    if "box_info" in df:
        df = df[df["box_info"] == "boxes"]  # only results that drew at least one box
    last = {}
    for row_id, g in df.groupby("row_id", sort=True):
        last[str(g["image_name"].iloc[0]).strip().lower()] = g  # latest result per image
    idx = index_by_name(find_images(args.images))
    if args.triage:
        t = pd.read_csv(args.triage)
        ok = {Path(str(p)).name.strip().lower() for p, d in zip(t["path"], t["decision"])
              if d in ("keep", "annotated")}
        last = {k: v for k, v in last.items() if k in ok}
    items = sorted((k, idx[k]) for k in last if k in idx)

    out = Path(args.out_dir) / f"ratings_{args.mode}_{args.rater}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["image_name", "rating"])
    rated = dict(zip(done["image_name"], done["rating"]))
    todo = [it for it in items if it[0] not in rated]
    print(f"{len(rated)} already rated, {len(todo)} to go -> {out}")

    keys, win = MODES[args.mode], f"rate boxes ({HELP[args.mode]})"
    history, i = [], 0

    def save():
        pd.DataFrame({"image_name": list(rated), "rating": list(rated.values())}).to_csv(out, index=False)

    while i < len(todo):
        name, path = todo[i]
        img = read_image(path, ignore_exif=args.ignore_exif)
        if img is None:
            i += 1
            continue
        h, w = img.shape[:2]
        t = max(2, int(round(max(h, w) / 400)))
        for _, b in last[name].iterrows():
            cv2.rectangle(img, (int(b.x0 * w), int(b.y0 * h)), (int(b.x1 * w), int(b.y1 * h)), (0, 0, 255), t)
        s = min(1400 / w, 850 / h, 1.0)
        view = cv2.resize(img, (int(w * s), int(h * s))) if s < 1 else img
        reason = str(last[name]["defect_type_reason"].iloc[0]) if "defect_type_reason" in last[name] else ""
        cv2.rectangle(view, (0, 0), (view.shape[1], 24), (0, 0, 0), -1)
        cv2.putText(view, f"{i + 1}/{len(todo)} {name}", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(win, view)
        if args.mode == "qa" and reason and reason != "nan":
            print(f"[{i + 1}] AI says: {reason[:300]}")
        key = cv2.waitKey(0) & 0xFF
        if key == ord("q"):
            break
        if key == ord("u") and history:
            rated.pop(history.pop(), None)
            i = max(0, i - 1)
            continue
        if key in keys:
            rated[name] = keys[key]
            history.append(name)
            i += 1
            if len(history) % 10 == 0:
                save()
    save()
    cv2.destroyAllWindows()
    r = pd.Series([v for v in rated.values() if v != "skip"])
    print("\n=== SUMMARY (counts only; safe to share) ===")
    if len(r):
        print((r.value_counts().to_frame("count").assign(pct=lambda d: (100 * d["count"] / len(r)).round(0))).to_string())


if __name__ == "__main__":
    main()
