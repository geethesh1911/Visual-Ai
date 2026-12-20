"""Ask Gemini (zero-shot, no reference photos) for defect boxes on your own photos.

Best model on our public metal benchmark: gemini-robotics-er-2-preview (bench/RESULTS.md).
Uses the same prompt and code as the benchmark (bench/run_vlm.py, variant yx1000, --n-ref 0).

Setup, once (key from https://aistudio.google.com -> Get API key; never put it in a file or chat):
    PowerShell:  $env:VLM_API_KEY = "<your key>"
    Git Bash:    export VLM_API_KEY=<your key>

    # cleaned images (marks removed) + the images you kept in triage
    python scripts/gemini_boxes.py --images work/cleaned --triage work/triage.csv --out work/gemini
Free-tier quota is small (about 30 images a day for this model); just run the same command
again the next day, it continues where it stopped.

Writes work/gemini/predictions.csv in the same layout as extract_predictions.py
(image_name, box_info, box_idx, x0, y0, x1, y1), so draw_predictions.py, rate_boxes.py and
score_vs_marks.py all work with it. image_name is the ORIGINAL file name (for cleaned images,
the name before the marks were removed), so it lines up with the app's predictions.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import find_images  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", nargs="*", default=[], help="folders/files to run on (e.g. work/cleaned)")
    ap.add_argument("--triage", help="triage.csv: also run on every image you marked 'keep'")
    ap.add_argument("--out", default="work/gemini")
    ap.add_argument("--model", default="gemini-robotics-er-2-preview")
    ap.add_argument("--base-url", default="https://generativelanguage.googleapis.com/v1beta/openai")
    ap.add_argument("--min-interval", type=float, default=5, help="seconds between calls (free tier limits)")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if not os.environ.get("VLM_API_KEY"):
        sys.exit("Set VLM_API_KEY first (see the top of this file).")

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    # cleaned images: map back to their original names via marks.jsonl, skip rejected ones
    orig_name, rejected = {}, set()
    for d in a.images:
        mj = Path(d) / "marks.jsonl"
        if mj.exists():
            for l in open(mj):
                r = json.loads(l); orig_name[Path(r["cleaned"]).name] = r["image_name"]
        rv = Path(d) / "review.csv"
        if rv.exists():
            t = pd.read_csv(rv); rejected |= set(t.loc[t["decision"] == "rejected", "image_name"])
    paths = [p for p in find_images(a.images) if "masks" not in p.parts and "sheets" not in p.parts]
    if a.triage:
        t = pd.read_csv(a.triage)
        paths += [Path(p) for p in t.loc[t["decision"] == "keep", "path"]]
    items, seen = [], set()
    for p in paths:
        name = orig_name.get(p.name, p.name)
        if name in rejected or name in seen or not p.exists():
            continue
        seen.add(name)
        items.append({"id": name, "image": str(p), "refs": [], "label": "anomaly"})
    man = out / "manifest.jsonl"
    man.write_text("".join(json.dumps(i) + "\n" for i in items))
    raw = out / f"{a.model}_raw.jsonl"
    print(f"{len(items)} images -> {a.model}")
    env = {**os.environ, "VLM_BASE_URL": a.base_url, "VLM_MODEL": a.model}
    cmd = [sys.executable, str(ROOT / "bench" / "run_vlm.py"), "--manifest", str(man), "--variant", "yx1000",
           "--n-ref", "0", "--min-interval", str(a.min_interval), "--stop-after-429", "3", "--out", str(raw)]
    if a.limit:
        cmd += ["--limit", str(a.limit)]
    subprocess.run(cmd, env=env, check=False)

    rows, done, failed = [], 0, 0
    for l in open(raw):
        r = json.loads(l)
        if "error" in r:
            failed += 1; continue
        done += 1
        if not r["boxes"]:
            rows.append({"image_name": r["id"], "defect": False, "box_info": "empty", "box_idx": None})
        for k, b in enumerate(r["boxes"]):
            rows.append({"image_name": r["id"], "defect": True, "box_info": "boxes", "box_idx": k,
                         "x0": b[0], "y0": b[1], "x1": b[2], "y1": b[3]})
    pd.DataFrame(rows).to_csv(out / "predictions.csv", index=False)
    print(f"done {done}/{len(items)} images ({failed} failed, usually quota: run again tomorrow) -> {out / 'predictions.csv'}")


if __name__ == "__main__":
    main()
