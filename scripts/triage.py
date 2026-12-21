"""Audit image folders, then review flagged photos and save decisions.
Press k to keep, a for annotated, j for junk, b for blurry or d for duplicate.
Use u to undo or q to save and quit. Repeat with --audit to resume.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import find_images, read_image, write_image  # noqa: E402

KEYS = {
    ord("k"): "keep",
    ord("j"): "junk",
    ord("b"): "blurry",
    ord("d"): "duplicate",
    ord("a"): "annotated",
}
WIN = "triage  (k keep | a has drawn marks | j junk | b blurry | d duplicate | u undo | q quit)"


def dhash(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def scan(args):
    out = args.audit_dir
    thumbs = out / "thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)

    face_det = None
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        face_det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    else:
        print(
            "[note] This OpenCV build has no face detector; 'person?' flags are off. "
            "Install opencv-python<5 to enable them."
        )

    paths = find_images(args.images)
    if not paths:
        sys.exit("No images found. Check the --images folders.")
    print(f"Scanning {len(paths)} images ...")

    rows = []
    for k, p in enumerate(paths):
        raw = p.read_bytes()
        row = {
            "path": str(p),
            "file": p.name,
            "folder": p.parent.name,
            "md5": hashlib.md5(raw).hexdigest(),
            "readable": True,
        }
        img = read_image(p)
        if img is None:
            row["readable"] = False
            rows.append(row)
            continue
        h, w = img.shape[:2]
        s = 1024 / max(h, w)
        small = (
            cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
            if s < 1
            else img
        )
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        # Strict settings: round, textured parts (gears, flanges) easily fool this detector.
        fmin = max(40, int(min(gray.shape[:2]) * 0.12))
        faces = face_det.detectMultiScale(gray, 1.1, 10, minSize=(fmin, fmin)) if face_det else []
        bodies = []  # the upper-body detector fired on too many parts to be useful
        row.update(
            {
                "width": w,
                "height": h,
                "blur_score": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
                "brightness": float(gray.mean()),
                "overexposed_frac": float((gray >= 250).mean()),
                "underexposed_frac": float((gray <= 5).mean()),
                "faces": int(len(faces)),
                "bodies": int(len(bodies)),
            }
        )
        row["_hash"] = dhash(gray)
        tn = cv2.resize(
            small,
            (
                max(1, int(small.shape[1] * 240 / max(small.shape[:2]))),
                max(1, int(small.shape[0] * 240 / max(small.shape[:2]))),
            ),
        )
        row["thumb"] = f"thumbs/{k:05d}.jpg"
        write_image(out / row["thumb"], tn)
        rows.append(row)
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(paths)}")

    df = pd.DataFrame(rows)
    ok = df["readable"]

    # exact duplicates: same bytes
    df["exact_dup_of"] = ""
    first = {}
    for i, r in df.iterrows():
        if r["md5"] in first:
            df.at[i, "exact_dup_of"] = df.at[first[r["md5"]], "file"]
        else:
            first[r["md5"]] = i

    # near duplicates: perceptual hash within threshold -> groups
    idx = df.index[ok].tolist()
    uf = UnionFind(len(df))
    hashes = [rows[i]["_hash"] for i in idx]
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            if hamming(hashes[a], hashes[b]) <= args.dup_threshold:
                uf.union(idx[a], idx[b])
    groups = {}
    for i in idx:
        groups.setdefault(uf.find(i), []).append(i)
    df["near_dup_group"] = -1
    df["near_dup_size"] = 1
    gid = 0
    for members in groups.values():
        if len(members) > 1:
            for i in members:
                df.at[i, "near_dup_group"] = gid
                df.at[i, "near_dup_size"] = len(members)
            gid += 1

    blur_cut = float(np.percentile(df.loc[ok, "blur_score"], args.blur_percentile)) if ok.any() else 0
    flags = []
    for _, r in df.iterrows():
        f = []
        if not r["readable"]:
            f.append("unreadable")
        else:
            if r["blur_score"] <= blur_cut:
                f.append("blurry?")
            if r["faces"] > 0 or r["bodies"] > 0:
                f.append("person?")
            if r["brightness"] < 40 or r["underexposed_frac"] > 0.5:
                f.append("too_dark?")
            if r["overexposed_frac"] > 0.25:
                f.append("glare?")
            if r["near_dup_size"] > 1:
                f.append("near_dup")
        if r["exact_dup_of"]:
            f.append("exact_dup")
        flags.append(";".join(f))
    df["flags"] = flags
    df = df.drop(columns=["_hash"], errors="ignore")
    df.to_csv(out / "audit.csv", index=False)

    # HTML contact sheet, flagged images first
    order = df.assign(_n=df["flags"].str.len() > 0).sort_values(
        ["_n", "near_dup_group"], ascending=[False, True]
    )
    cells = []
    for _, r in order.iterrows():
        if not isinstance(r.get("thumb"), str):
            continue
        cap = html.escape(f"{r['file']} | {r['flags'] or 'ok'} | blur {r['blur_score']:.0f}")
        cells.append(
            f'<figure><img src="{r["thumb"]}" loading="lazy"><figcaption>{cap}</figcaption></figure>'
        )
    (out / "audit.html").write_text(
        "<!doctype html><meta charset=utf-8><title>Image audit</title><style>"
        "body{font:12px sans-serif;display:flex;flex-wrap:wrap;gap:8px}"
        "figure{margin:0;width:250px}img{max-width:240px;max-height:240px}</style>" + "".join(cells),
        encoding="utf-8",
    )

    # Counts by audit flag
    n = len(df)
    print("\nSummary")
    print(f"images scanned           : {n}")
    print(f"unreadable               : {int((~ok).sum())}")
    print(f"exact duplicates         : {int((df['exact_dup_of'] != '').sum())}")
    print(f"in near-duplicate groups : {int((df['near_dup_size'] > 1).sum())} images in {gid} groups")
    for tag in ["blurry?", "person?", "too_dark?", "glare?"]:
        print(f"flagged {tag:<17}: {int(df['flags'].str.contains(tag, regex=False).sum())}")
    print(f"blur cutoff (bottom {args.blur_percentile:.0f}%) : {blur_cut:.1f}")
    print(f"no flags                 : {int((df['flags'] == '').sum())}")
    print(f"\nWrote {out / 'audit.csv'} and {out / 'audit.html'} (open the HTML in a browser).")
    print("Flags are suggestions. Confirm them with triage.py ('person?' in particular is often wrong).")

    return out / "audit.csv"


def fit(img, max_w=1400, max_h=850):
    h, w = img.shape[:2]
    s = min(max_w / w, max_h / h, 1.0)
    return cv2.resize(img, (int(w * s), int(h * s))) if s < 1 else img


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--audit", type=Path, help="Use an existing audit CSV.")
    source.add_argument("--images", nargs="+", help="Scan image folders before triage.")
    ap.add_argument("--audit-dir", type=Path, default=Path("work/audit"))
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--dup-threshold", type=int, default=6)
    ap.add_argument("--blur-percentile", type=float, default=10)
    ap.add_argument("--out", default="work/triage.csv")
    args = ap.parse_args()

    path = args.audit or scan(args)
    if args.audit_only:
        return
    audit = pd.read_csv(path).fillna({"flags": ""})
    audit["_flagged"] = audit["flags"].astype(str).str.len() > 0
    audit = audit.sort_values(["_flagged", "near_dup_group", "path"], ascending=[False, True, True])

    out = Path(args.out)
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["path", "decision"])
    decided = dict(zip(done["path"], done["decision"]))
    if "exact_dup_of" in audit:
        for _, r in audit[audit["exact_dup_of"].fillna("") != ""].iterrows():
            decided.setdefault(r["path"], "duplicate")
    todo = [r for _, r in audit.iterrows() if r["path"] not in decided]
    history: list[str] = []
    print(f"{len(decided)} already decided, {len(todo)} to go.")

    def save():
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"path": list(decided), "decision": list(decided.values())}).to_csv(
            out, index=False
        )

    i = 0
    while i < len(todo):
        r = todo[i]
        img = read_image(r["path"])
        if img is None:
            decided[r["path"]] = "junk"
            history.append(r["path"])
            i += 1
            continue
        view = fit(img).copy()
        label = f"{i + 1}/{len(todo)}  {Path(r['path']).name}  flags: {r['flags'] or 'none'}"
        cv2.rectangle(view, (0, 0), (view.shape[1], 28), (0, 0, 0), -1)
        cv2.putText(
            view, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
        )
        cv2.imshow(WIN, view)
        key = cv2.waitKey(0) & 0xFF
        if key == ord("q"):
            break
        if key == ord("u") and history:
            last = history.pop()
            decided.pop(last, None)
            i = max(0, i - 1)
            continue
        if key in KEYS:
            decided[r["path"]] = KEYS[key]
            history.append(r["path"])
            i += 1
            if len(history) % 10 == 0:
                save()
    save()
    cv2.destroyAllWindows()
    counts = pd.Series(list(decided.values())).value_counts()
    print("\nSummary")
    print(counts.to_string())
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
