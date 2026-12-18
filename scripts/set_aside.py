"""Move images with a given triage decision out of the image folders (nothing is deleted).

Typical use: you pressed 'd' in triage.py for images with drawn marks (scribbles, text,
circles, boxes). triage.py stores 'd' as "duplicate", and it also marks exact byte-for-byte
copies "duplicate" by itself. With --audit, those automatic copies are skipped, so only the
images you pressed 'd' on are moved.

    # 1. see what would move (moves nothing)
    python scripts/set_aside.py --triage work/triage.csv --audit work/audit/audit.csv
    # 2. move them
    python scripts/set_aside.py --triage work/triage.csv --audit work/audit/audit.csv --go
    # undo: move everything back, using the log written in step 2
    python scripts/set_aside.py --undo work/set_aside/moved.csv --go

Their triage.csv rows are relabelled "annotated", so the other scripts treat them as
"has drawn marks" and never as test images.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd


def unique_dest(folder: Path, name: str) -> Path:
    dest = folder / name
    stem, suf, n = dest.stem, dest.suffix, 1
    while dest.exists():
        dest = folder / f"{stem}_{n}{suf}"
        n += 1
    return dest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--triage", default="work/triage.csv")
    ap.add_argument("--audit", help="audit.csv: skip images the audit found to be exact copies")
    ap.add_argument("--decision", default="duplicate", help="which decision to move (default: duplicate = 'd')")
    ap.add_argument("--to", default="work/set_aside", help="folder to move them into")
    ap.add_argument("--keep-label", action="store_true", help="do not relabel them 'annotated' in triage.csv")
    ap.add_argument("--undo", help="moved.csv from an earlier run: move those files back")
    ap.add_argument("--go", action="store_true", help="actually move files (default: only show what would move)")
    a = ap.parse_args()

    if a.undo:
        log = pd.read_csv(a.undo)
        back = 0
        for src, dst in zip(log["from"], log["to"]):
            if Path(dst).exists() and not Path(src).exists():
                if a.go:
                    Path(src).parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(dst, src)
                back += 1
        print(f"{'moved back' if a.go else 'would move back'}: {back} of {len(log)}")
        if a.go and "old_decision" in log:
            t = pd.read_csv(a.triage)
            old = dict(zip(log["from"], log["old_decision"]))
            t["decision"] = [old.get(p, d) for p, d in zip(t["path"], t["decision"])]
            t.to_csv(a.triage, index=False)
            print(f"restored their decisions in {a.triage}")
        return

    t = pd.read_csv(a.triage)
    pick = t["decision"] == a.decision
    if a.audit:
        au = pd.read_csv(a.audit).fillna({"exact_dup_of": ""})
        auto = set(au.loc[au["exact_dup_of"].astype(str) != "", "path"])
        n_auto = int((pick & t["path"].isin(auto)).sum())
        pick &= ~t["path"].isin(auto)
        print(f"skipping {n_auto} exact copies the audit found (marked '{a.decision}' automatically)")
    rows = t[pick]
    missing = [p for p in rows["path"] if not Path(p).exists()]
    print(f"'{a.decision}' images to move: {len(rows)}  (files not found: {len(missing)})")
    for p in list(rows["path"])[:10]:
        print("  ", p)
    if len(rows) > 10:
        print(f"   ... and {len(rows) - 10} more")
    if not a.go:
        print("\nNothing moved. Look at a few of the files above; if they are the right ones, add --go.")
        return

    folder = Path(a.to)
    folder.mkdir(parents=True, exist_ok=True)
    log = []
    for p in rows["path"]:
        if not Path(p).exists():
            continue
        dest = unique_dest(folder, Path(p).name)
        shutil.move(p, dest)
        log.append({"from": p, "to": str(dest), "old_decision": a.decision})
    log_path = folder / "moved.csv"
    if log_path.exists():
        log = pd.read_csv(log_path).to_dict("records") + log
    pd.DataFrame(log).to_csv(log_path, index=False)
    if not a.keep_label:
        t.loc[pick, "decision"] = "annotated"
        t.to_csv(a.triage, index=False)
    print(f"moved {len(log)} files to {folder}  (undo log: {log_path})")


if __name__ == "__main__":
    main()
