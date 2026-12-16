"""Step 2: confirm which images are usable, one at a time (flagged images first).

Keys:
  k = keep (usable product image)
  j = junk (not the product: people, screens, random objects, noise)
  b = too blurry or too dark to judge
  d = duplicate of an image already kept
  a = usable, but has drawn marks on it (text like "NOT OK", circles, boxes, arrows)
      -> kept out of the test set, since the marks give the answer away
Exact byte-for-byte duplicates are marked 'duplicate' automatically and not shown.
  u = undo last decision     q = quit (progress is saved; run again to resume)

    python scripts/triage.py --audit work/audit/audit.csv --out work/triage.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import read_image  # noqa: E402

KEYS = {ord("k"): "keep", ord("j"): "junk", ord("b"): "blurry", ord("d"): "duplicate",
        ord("a"): "annotated"}
WIN = "triage  (k keep | a has drawn marks | j junk | b blurry | d duplicate | u undo | q quit)"


def fit(img, max_w=1400, max_h=850):
    h, w = img.shape[:2]
    s = min(max_w / w, max_h / h, 1.0)
    return cv2.resize(img, (int(w * s), int(h * s))) if s < 1 else img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit", required=True)
    ap.add_argument("--out", default="work/triage.csv")
    args = ap.parse_args()

    audit = pd.read_csv(args.audit).fillna({"flags": ""})
    audit["_flagged"] = audit["flags"].str.len() > 0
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
        pd.DataFrame({"path": list(decided), "decision": list(decided.values())}).to_csv(out, index=False)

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
        cv2.putText(view, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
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
    print("\n=== SUMMARY (counts only; safe to share) ===")
    print(counts.to_string())
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
