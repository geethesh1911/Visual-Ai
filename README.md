# Visual-Ai

Compare inspection boxes against a single-photo model. Images, predictions and review results stay on the local machine.

## Review photos

From the project folder, with the Python environment active, run

```powershell
python scripts/context_review.py
```

The viewer opens automatically. It reads `work/triage.csv` and `work/predictions.csv` and groups app boxes by photo. Only unique filenames marked `keep` qualify. Select **No overlap with app** to see the largest disagreements first.

| Option | Effect |
| --- | --- |
| `--all` | Include kept photos without app boxes. |
| `--blind` | Hide predictions while you mark defects or confirm clean photos. |
| `--focus` | Add the previous zoom, app-guided zoom and box tightening to the comparison menu. |
| `--no-open` | Write the report without opening a browser. |

Reopen `work/context/<run>/compare.html` with its photos folder beside it. The browser saves marks locally when storage is available. **Save aggregate scores** exports counts and overlap scores without filenames or photos. The local index contains file paths.

For a fair comparison, run with `--all --blind` and review a representative sample. Drag a box around each visible defect. Skip uncertain photos. The model can draw boxes on clean parts and currently proposes at most one location per image.

## First run

Review needs NumPy and OpenCV. Install the full requirements for spreadsheet import, triage and labeling.

```powershell
python -m pip install -r requirements.txt
python scripts/triage.py --images data
python scripts/extract_predictions.py --sheet data/results.xlsx
```

Use `--audit-only` to stop after scanning. Resume with `python scripts/triage.py --audit work/audit/audit.csv`. Add `--images data` to the spreadsheet command to save overlays.

## Other tools

- `scripts/label_boxes.py` saves reference labels for use with `scripts/evaluate_boxes.py`.
- `scripts/set_aside.py` previews file moves and supports undo from a move log.
- `model/` contains the CPU model, weight index and license.
- [Benchmarks and tests](bench/README.md) cover localization and background clutter.

The older review and experiment scripts are available in [the previous version](https://github.com/geethesh1911/Visual-Ai/tree/43cc3ec4e60c6b55efd31a934c4a6e5bd8fdf5a4).
