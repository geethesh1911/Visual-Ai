"""Import app predictions from a results spreadsheet and optionally draw overlays."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    as_box_list,
    clean_box,
    find_images,
    index_by_name,
    parse_maybe_json,
    read_image,
    write_image,
)

BOX_KEYS = ("boxes", "bboxes", "bbox", "bounding_boxes", "box")


def find_col(df, names):
    low = {c.strip().lower(): c for c in df.columns}
    for n in names:
        if n in low:
            return low[n]
    return None


def find_in_dict(d, depth=0):
    if not isinstance(d, dict) or depth > 3:
        return None
    for k, v in d.items():
        if str(k).lower() in BOX_KEYS:
            b = as_box_list(v)
            if b is not None:
                return b
    for v in d.values():
        if isinstance(v, dict):
            b = find_in_dict(v, depth + 1)
            if b is not None:
                return b
    return None


def draw_overlays(pred, args):
    idx = index_by_name(find_images(args.images))
    out = Path(args.overlays)
    drawn = missing = 0
    for row_id, g in pred.groupby("row_id", sort=True):
        name = str(g["image_name"].iloc[0]).strip()
        boxes = g.dropna(subset=["x0"]) if "x0" in g else g.iloc[0:0]
        if args.only_with_boxes and boxes.empty:
            continue
        p = idx.get(name.lower())
        if p is None:
            missing += 1
            continue
        img = read_image(p, ignore_exif=args.ignore_exif)
        if img is None:
            missing += 1
            continue
        h, w = img.shape[:2]
        t = max(2, int(round(max(h, w) / 400)))
        for _, b in boxes.iterrows():
            p0 = (int(b.x0 * w), int(b.y0 * h))
            p1 = (int(b.x1 * w), int(b.y1 * h))
            cv2.rectangle(img, p0, p1, (0, 0, 255), t)
            cv2.putText(
                img,
                str(int(b.box_idx)),
                (p0[0] + 3, p0[1] + 12 * t),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4 * t,
                (0, 0, 255),
                max(1, t // 2),
                cv2.LINE_AA,
            )
        if "box_info" in g and g["box_info"].iloc[0] == "missing":
            continue
        verdict = g["defect"].iloc[0]
        conf = g["confidence"].iloc[0]
        txt = f"AI defect={verdict} conf={conf} boxes={len(boxes)} row={row_id}"
        bar = 14 * t
        cv2.rectangle(img, (0, 0), (w, bar), (0, 0, 0), -1)
        cv2.putText(
            img,
            txt,
            (6, int(bar * 0.75)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35 * t,
            (255, 255, 255),
            max(1, t // 2),
            cv2.LINE_AA,
        )
        write_image(out / f"row{int(row_id):05d}_{Path(name).stem}.jpg", img)
        drawn += 1
    print(f"Drew {drawn} images into {out}. Not found or unreadable: {missing}.")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--sheet", required=True, help=".xlsx or .csv export of the results table")
    ap.add_argument("--sheet-name", default=0, help="Excel sheet name or index (default first)")
    ap.add_argument(
        "--boxes-column", default=None, help="Column holding the boxes, if auto-detect fails"
    )
    ap.add_argument("--out", default="work/predictions.csv")
    ap.add_argument("--images", nargs="+", help="Also draw boxes on photos from these folders.")
    ap.add_argument("--overlays", default="work/overlays")
    ap.add_argument("--ignore-exif", action="store_true")
    ap.add_argument("--only-with-boxes", action="store_true")
    args = ap.parse_args()

    p = Path(args.sheet)
    df = pd.read_csv(p) if p.suffix.lower() == ".csv" else pd.read_excel(p, sheet_name=args.sheet_name)
    print(f"Columns found: {list(df.columns)}")

    name_col = find_col(df, ["image_name", "image", "file", "filename"])
    path_col = find_col(df, ["image_volume_path", "image_path", "path"])
    defect_col = find_col(df, ["defect"])
    conf_col = find_col(df, ["confidence_score", "confidence"])
    meta_col = find_col(df, ["metadata"])
    fb_col = find_col(df, ["feedback", "vote", "human_feedback"])
    box_col = (
        df.columns[df.columns.str.lower() == args.boxes_column.lower()][0]
        if args.boxes_column
        else find_col(df, list(BOX_KEYS))
    )

    # If no named column, try any column whose cells parse as box lists.
    if box_col is None:
        for c in df.columns:
            sample = df[c].dropna().head(50)
            parsed = [as_box_list(v) for v in sample]
            if sample.size and sum(b is not None and len(b) > 0 for b in parsed) >= max(
                1, len(sample) // 5
            ):
                box_col = c
                break
    print(f"Using: image name={name_col!r}, path={path_col!r}, boxes={box_col!r}, metadata={meta_col!r}")
    if name_col is None and path_col is None:
        sys.exit("Could not find an image name or path column. Check the spreadsheet headers.")

    out_rows, stats = (
        [],
        {
            "rows": len(df),
            "rows_with_boxes": 0,
            "boxes": 0,
            "dropped_invalid_boxes": 0,
            "defect_true_no_boxes": 0,
            "defect_false_with_boxes": 0,
            "no_box_info": 0,
        },
    )
    for i, r in df.iterrows():
        name = r[name_col] if name_col else Path(str(r[path_col]).replace("\\", "/")).name
        name = str(name).strip()
        boxes = as_box_list(r[box_col]) if box_col else None
        if boxes is None and meta_col:
            boxes = find_in_dict(parse_maybe_json(r[meta_col]))
        defect = (
            str(r[defect_col]).strip().lower() in {"true", "yes", "1", "1.0"} if defect_col else None
        )
        base = {
            "row_id": i,
            "image_name": name,
            "defect": defect,
            "confidence": r[conf_col] if conf_col else None,
            "feedback": r[fb_col] if fb_col else None,
        }
        if boxes is None:
            stats["no_box_info"] += 1
            out_rows.append({**base, "box_info": "missing", "box_idx": None})
            continue
        clean = [c for c in (clean_box(b) for b in boxes) if c]
        stats["dropped_invalid_boxes"] += len(boxes) - len(clean)
        if clean:
            stats["rows_with_boxes"] += 1
            stats["boxes"] += len(clean)
            if defect is False:
                stats["defect_false_with_boxes"] += 1
        elif defect:
            stats["defect_true_no_boxes"] += 1
        if not clean:
            out_rows.append({**base, "box_info": "empty", "box_idx": None})
        for k, b in enumerate(clean):
            out_rows.append(
                {
                    **base,
                    "box_info": "boxes",
                    "box_idx": k,
                    "x0": b[0],
                    "y0": b[1],
                    "x1": b[2],
                    "y1": b[3],
                }
            )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pred = pd.DataFrame(out_rows)
    pred.to_csv(out, index=False)
    if args.images:
        draw_overlays(pred, args)
    print("\nSummary")
    for k, v in stats.items():
        print(f"{k:<26}: {v}")
    if stats["no_box_info"] == stats["rows"]:
        print("\nNo boxes found anywhere. The boxes are probably not stored in this export:")
        print("ask whether the app saves its 'Raw model boxes' log, or re-run the model to get them.")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
