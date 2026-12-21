# Visual-Ai: defect box evaluation tools

Tools to clean an inspection image set, draw reference boxes, and measure how accurate
a model's defect bounding boxes are.

## Compare independent boxes offline

With the original photos, `work/triage.csv` and `work/predictions.csv` available,
run `python scripts/context_review.py` from this directory. The browser opens a
local comparison of the previous full-image response, the app boxes and the
new candidate. Select **No overlap with app** to inspect disagreements first.
Use `--all --blind` to include kept photos without boxes and mark defects
before revealing predictions. See the [review guide](scripts/PLANT_REVIEW.md).
This experiment can propose a box on a clean part. Keep it out of pass/fail decisions.

## Review existing boxes on the work PC

From the repository root with your Python environment active, run these commands.
You need the original photos, `work/triage.csv` and `work/predictions.csv` on this PC.

```powershell
git pull --ff-only origin main
python -m pip install -r requirements-review.txt
python scripts/plant_review.py --compare
```

If NumPy and OpenCV are already installed, you can skip the pip step.
Python 3.15 runs the same bundled weights with NumPy. There is no need to
change Python versions or create another environment.

The browser opens `compare.html` with all eligible app boxes, raw candidates and
the reasons each change was accepted or skipped. For a blind review, omit
`--compare` and open `review.html` before inspecting any labeled results. The bundled CPU model
runs offline and proposes tighter boxes on eligible photos marked `keep`.
The originals stay unchanged. See [review instructions](scripts/PLANT_REVIEW.md)
and [public benchmark results](bench/METAL_RESULTS.md).

## Setup (once)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Unzip the image archives into folders, e.g. `data/site1`, `data/site2`.
Put outputs in `work/` (already git-ignored; never commit data or results).

## Workflow

| Step | Script | What it does |
|---|---|---|
| 1 | `audit_images.py` | Flags unreadable, blurry, dark/glare, duplicate and people images. Writes `audit.csv` + `audit.html` contact sheet. |
| 2 | `triage.py` | You confirm each image: keep / junk / blurry / duplicate (flagged ones first). |
| 2b | `set_aside.py` | Optional: moves images with one triage decision (e.g. the ones you pressed `d` on) into `work/set_aside`, with an undo log. Nothing is deleted. |
| 3 | `extract_predictions.py` | Pulls the AI's boxes out of the results spreadsheet. |
| 4 | `draw_predictions.py` | Draws the AI's boxes on the images so you can look at them. |
| 5 | `label_boxes.py` | You draw tight reference boxes (with zoom). |
| 6 | `evaluate_boxes.py` | Scores AI boxes (or a second annotator) against the reference. |
| – | `box_stats.py` | Box size and edge statistics; boxes on junk images. No reference needed. |
| – | `rate_boxes.py` | One-key ratings of the AI boxes: `basic` mode (on/off the part) or `qa` mode (good/loose/wrong/false alarm/missed). |

```bash
python scripts/audit_images.py --images data/site1 data/site2 --out work/audit
python scripts/triage.py --audit work/audit/audit.csv --out work/triage.csv
python scripts/extract_predictions.py --sheet path/to/results.xlsx --out work/predictions.csv
python scripts/draw_predictions.py --pred work/predictions.csv --images data/site1 data/site2 --out work/overlays
python scripts/label_boxes.py --triage work/triage.csv --annotator A --sample 250
python scripts/evaluate_boxes.py --gt work/labels/labels_A.jsonl --pred work/predictions.csv --overlays work/eval_overlays --group-level 1
```

Human ceiling: have a second person label the same images
(`--annotator B --sample 250`, same default seed), then:

```bash
python scripts/evaluate_boxes.py --gt work/labels/labels_A.jsonl --pred-labels work/labels/labels_B.jsonl
```

## Metrics

Each one is computed over the images labelled `boxed` (has a defect) or `no_defect`; images marked unsure are excluded.

- **recall@IoU t**: share of reference boxes matched one-to-one by a predicted box with IoU ≥ t (0.1, 0.3, 0.5, 0.75).
- **precision@IoU0.5**: share of predicted boxes on defect images that match a reference box.
- **mean_best_IoU**: average, over reference boxes, of the best IoU of any predicted box (0 if none).
- **center_hit_rate**: share of reference boxes with a predicted box centre inside them (useful for tiny defects).
- **looseness_median**: median of predicted area ÷ reference area for matched boxes (1.0 = same size; 2.5 = 2.5× too big).
- **defect_images_with_no_box** / **clean_images_with_a_box**: missed images and boxes on clean parts.
- 95% bootstrap intervals over images for the headline numbers.

## Notes

- Box format expected from the model: `[x0, y0, x1, y1]` as fractions of width and height (0–1).
- Phone photos: images are rotated upright using EXIF by default. If boxes look rotated
  90° in `draw_predictions.py`, use `--ignore-exif`.
- Draw reference boxes without looking at the AI's boxes (`p` key off), to avoid bias.
- Only share the printed SUMMARY blocks (counts and scores) outside the company, and only if allowed.
