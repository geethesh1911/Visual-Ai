"""Step 1: find junk images (unreadable, blurry, dark/bright, exact and near duplicates, people).

Nothing is deleted. Results go to a CSV and a local HTML contact sheet, which you
confirm by eye with triage.py.

    python scripts/audit_images.py --images path/to/amc_mumbai path/to/pes_suzhou --out work/audit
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", nargs="+", required=True, help="Image folders (unzipped).")
    ap.add_argument("--out", default="work/audit", help="Output folder.")
    ap.add_argument("--dup-threshold", type=int, default=6,
                    help="Max differing bits (of 64) to call two images near-duplicates. Default 6.")
    ap.add_argument("--blur-percentile", type=float, default=10,
                    help="Flag the blurriest N%% as 'blurry?'. Default 10.")
    args = ap.parse_args()

    out = Path(args.out)
    thumbs = out / "thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)

    face_det = body_det = None
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        face_det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        body_det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_upperbody.xml")
    else:
        print("[note] This OpenCV build has no face detector; 'person?' flags are off. "
              "Install opencv-python<5 to enable them.")

    paths = find_images(args.images)
    if not paths:
        sys.exit("No images found. Check the --images folders.")
    print(f"Scanning {len(paths)} images ...")

    rows = []
    for k, p in enumerate(paths):
        raw = p.read_bytes()
        row = {"path": str(p), "file": p.name, "folder": p.parent.name,
               "md5": hashlib.md5(raw).hexdigest(), "readable": True}
        img = read_image(p)
        if img is None:
            row["readable"] = False
            rows.append(row)
            continue
        h, w = img.shape[:2]
        s = 1024 / max(h, w)
        small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else img
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        # Strict settings: round, textured parts (gears, flanges) easily fool this detector.
        fmin = max(40, int(min(gray.shape[:2]) * 0.12))
        faces = face_det.detectMultiScale(gray, 1.1, 10, minSize=(fmin, fmin)) if face_det else []
        bodies = []  # the upper-body detector fired on too many parts to be useful
        row.update({
            "width": w, "height": h,
            "blur_score": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            "brightness": float(gray.mean()),
            "overexposed_frac": float((gray >= 250).mean()),
            "underexposed_frac": float((gray <= 5).mean()),
            "faces": int(len(faces)), "bodies": int(len(bodies)),
        })
        row["_hash"] = dhash(gray)
        tn = cv2.resize(small, (max(1, int(small.shape[1] * 240 / max(small.shape[:2]))),
                                max(1, int(small.shape[0] * 240 / max(small.shape[:2])))))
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
    order = df.assign(_n=df["flags"].str.len() > 0).sort_values(["_n", "near_dup_group"], ascending=[False, True])
    cells = []
    for _, r in order.iterrows():
        if not isinstance(r.get("thumb"), str):
            continue
        cap = html.escape(f"{r['file']} | {r['flags'] or 'ok'} | blur {r['blur_score']:.0f}")
        cells.append(f'<figure><img src="{r["thumb"]}" loading="lazy"><figcaption>{cap}</figcaption></figure>')
    (out / "audit.html").write_text(
        "<!doctype html><meta charset=utf-8><title>Image audit</title><style>"
        "body{font:12px sans-serif;display:flex;flex-wrap:wrap;gap:8px}"
        "figure{margin:0;width:250px}img{max-width:240px;max-height:240px}</style>"
        + "".join(cells), encoding="utf-8")

    # Summary: counts only, safe to share
    n = len(df)
    print("\n=== SUMMARY (counts only; safe to share) ===")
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


if __name__ == "__main__":
    main()
