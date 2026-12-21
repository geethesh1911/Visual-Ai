"""Shared helpers: finding images, reading them safely, parsing boxes, IoU."""

from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path

import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def find_images(dirs: list[str]) -> list[Path]:
    """All image files under the given folders, sorted."""
    out: list[Path] = []
    for d in dirs:
        root = Path(d)
        if root.is_file() and root.suffix.lower() in IMAGE_EXTS:
            out.append(root)
            continue
        for dirpath, _, files in os.walk(root):
            for f in files:
                if Path(f).suffix.lower() in IMAGE_EXTS:
                    out.append(Path(dirpath) / f)
    return sorted(out)


def index_by_name(paths: list[Path]) -> dict[str, Path]:
    """Map file name -> path. Warns when two files share a name."""
    idx: dict[str, Path] = {}
    clashes = 0
    for p in paths:
        key = p.name.strip().lower()
        if key in idx:
            clashes += 1
            continue
        idx[key] = p
    if clashes:
        print(
            f"[warn] {clashes} image files share a file name with another; only the first is used.",
            file=sys.stderr,
        )
    return idx


def read_image(path: Path | str, ignore_exif: bool = False):
    """Read an image; works with non-ASCII Windows paths (cv2.imread does not).

    By default the EXIF orientation flag is applied (phone photos are rotated upright).
    Use ignore_exif=True if predicted boxes come out rotated relative to the defect.
    """
    import cv2

    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    flags = cv2.IMREAD_COLOR
    if ignore_exif:
        flags |= cv2.IMREAD_IGNORE_ORIENTATION
    return cv2.imdecode(data, flags)


def write_image(path: Path | str, img) -> None:
    import cv2

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".jpg", img)
    if ok:
        buf.tofile(str(path))


def parse_maybe_json(value):
    """Parse a cell that may hold JSON or a Python literal. Returns None if it can't."""
    if value is None:
        return None
    if isinstance(value, (list, dict)):
        return value
    if isinstance(value, float) and np.isnan(value):
        return None
    s = str(value).strip()
    if not s or s.lower() in {"null", "none", "nan", "[]"}:
        return [] if s == "[]" else None
    for loader in (json.loads, ast.literal_eval):
        try:
            return loader(s)
        except Exception:
            pass
    return None


def as_box_list(value) -> list[list[float]] | None:
    """Return a list of [x0, y0, x1, y1] if value looks like boxes, else None.

    Accepts [[x0,y0,x1,y1], ...], a single [x0,y0,x1,y1], or dicts with
    x0/y0/x1/y1 (or xmin/ymin/xmax/ymax) keys.
    """
    v = parse_maybe_json(value)
    if v is None:
        return None
    if isinstance(v, list) and len(v) == 0:
        return []
    if isinstance(v, list) and len(v) == 4 and all(isinstance(t, (int, float)) for t in v):
        v = [v]
    if not isinstance(v, list):
        return None
    boxes = []
    for b in v:
        if isinstance(b, dict):
            keys = [
                ("x0", "y0", "x1", "y1"),
                ("xmin", "ymin", "xmax", "ymax"),
                ("left", "top", "right", "bottom"),
            ]
            for k in keys:
                if all(kk in b for kk in k):
                    b = [b[kk] for kk in k]
                    break
            else:
                return None
        if not (isinstance(b, (list, tuple)) and len(b) == 4):
            return None
        try:
            b = [float(t) for t in b]
        except (TypeError, ValueError):
            return None
        boxes.append(b)
    return boxes


def clean_box(b: list[float]) -> list[float] | None:
    """Sort corners, clamp to [0,1], drop zero-area boxes (same rules as the app)."""
    x0, x1 = sorted((min(1.0, max(0.0, b[0])), min(1.0, max(0.0, b[2]))))
    y0, y1 = sorted((min(1.0, max(0.0, b[1])), min(1.0, max(0.0, b[3]))))
    if x1 <= x0 or y1 <= y0:
        return None
    return [x0, y0, x1, y1]


def iou(a, b) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def greedy_match(gts, preds, thr: float):
    """One-to-one match by highest IoU first. Returns list of (gt_i, pred_j, iou)."""
    pairs = sorted(
        ((iou(g, p), i, j) for i, g in enumerate(gts) for j, p in enumerate(preds)), reverse=True
    )
    used_g, used_p, out = set(), set(), []
    for v, i, j in pairs:
        if v < thr or v <= 0:
            break
        if i in used_g or j in used_p:
            continue
        used_g.add(i)
        used_p.add(j)
        out.append((i, j, v))
    return out
