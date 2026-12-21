"""Compare independent candidates on unique kept images. Everything stays local."""

import argparse
import csv
import json
import os
import webbrowser
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import cv2
from common import read_image, write_image

from model import SurfaceNumpy

HERE = Path(__file__).resolve().parent
COORDS = ["x0", "y0", "x1", "y1"]


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(path, records):
    if records:
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)


def app_boxes(group):
    boxes = []
    for row in group:
        if row["box_info"] != "boxes":
            continue
        try:
            x, y, u, v = [float(row[k]) for k in COORDS]
        except (ValueError, TypeError, KeyError):
            continue
        if 0 <= x < u <= 1 and 0 <= y < v <= 1 and [x, y, u, v] not in boxes:
            boxes.append([x, y, u, v])
    return boxes


def jobs(triage, predictions, include_all):
    paths = defaultdict(dict)
    for row in triage:
        p = Path(row["path"])
        paths[p.name.strip().casefold()][p] = row["decision"]
    groups = defaultdict(list)
    for row in predictions:
        groups[row["image_name"].strip().casefold()].append(row)
    for name in dict.fromkeys([*groups, *paths]):
        matches = paths[name]
        if len(matches) != 1 or next(iter(matches.values())) != "keep":
            continue
        boxes = app_boxes(groups[name])
        if boxes or include_all:
            yield next(iter(matches)), boxes


def disjoint(a, b):
    return bool(a and b and (min(a[2], b[2]) <= max(a[0], b[0]) or min(a[3], b[3]) <= max(a[1], b[1])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--triage", type=Path, default=Path("work/triage.csv"))
    parser.add_argument("--pred", type=Path, default=Path("work/predictions.csv"))
    parser.add_argument("--out", type=Path, default=Path("work/context"))
    parser.add_argument("--all", action="store_true", help="Include kept images with no valid app box.")
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument(
        "--blind", action="store_true", help="Start with predictions hidden for marking."
    )
    parser.add_argument(
        "--focus",
        action="store_true",
        help="Also compare zoom around the original response and each app box.",
    )
    args = parser.parse_args()
    if not args.triage.is_file() or not args.pred.is_file():
        parser.error("Run in the project root with work/triage.csv and work/predictions.csv present.")
    triage, predictions = rows(args.triage), rows(args.pred)
    if not triage or not {"path", "decision"} <= triage[0].keys():
        parser.error("Expected a triage CSV with path and decision.")
    if predictions and not {"image_name", "box_info"} <= predictions[0].keys():
        parser.error("Expected the extract_predictions.py CSV format.")
    queue = list(jobs(triage, predictions, args.all))
    if not queue:
        parser.error("No unique kept matches. Check filenames or use --all to include unboxed photos.")
    run = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    dest = args.out / run
    dest.mkdir(parents=True)
    print(f"Checking {len(queue)} unique photos with the bundled CPU model.", flush=True)
    engine = SurfaceNumpy()
    records, index = [], []
    counts = Counter()
    for i, (path, boxes) in enumerate(queue, 1):
        try:
            image = read_image(path)
        except (OSError, cv2.error):
            image = None
        if image is None:
            counts["unreadable"] += 1
            continue
        result = engine.locate(image, boxes if args.focus else None)
        moved = disjoint(result["raw"], result["result"])
        apart = bool(boxes and all(disjoint(b, result["result"]) for b in boxes))
        img = f"photos/{i:05d}.jpg"
        h, w = image.shape[:2]
        s = min(1, 2000 / max(h, w))
        thumb = cv2.resize(
            image, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA
        )
        write_image(dest / img, thumb)
        if not (dest / img).is_file():
            raise OSError("Could not save preview")
        records.append(dict(id=i, img=img, app=boxes, moved=moved, apart=apart, **result))
        index.append(
            dict(
                case=i,
                path=str(path),
                app_boxes=len(boxes),
                moved=moved,
                zoom=result["zoom"],
                **dict(zip(COORDS, result["result"] or [None] * 4)),
            )
        )
        counts.update(
            photos=1,
            missing_app=int(not boxes),
            disjoint=int(moved),
            outside_app=int(apart),
            zoom=int(result["zoom"]),
        )
        print(f"{i}/{len(queue)} scanned, {counts['disjoint']} non-overlapping moves", flush=True)
    if not records:
        parser.error("No readable images. Check the paths in triage.csv.")
    save(dest / "index.csv", index)
    page = dest / "compare.html"
    template = (HERE / "context.html").read_text(encoding="utf-8")
    payload = json.dumps(dict(run=run, items=records, blind=args.blind), allow_nan=False)
    page.write_text(template.replace("/*DATA*/null", payload), encoding="utf-8")
    print("Local counts", dict(counts))
    print("Open", page.resolve())
    if not args.no_open:
        webbrowser.open(page.resolve().as_uri())


if __name__ == "__main__":
    main()
