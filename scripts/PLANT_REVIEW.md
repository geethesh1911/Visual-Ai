# Offline review of proposed box changes

From the Visual-Ai project root with its Python environment active, run the following in PowerShell.

```powershell
git pull --ff-only origin main
python -m pip install -r requirements-review.txt
python scripts/plant_review.py
```

If the existing environment already has NumPy and OpenCV, skip the pip step. Only installation needs a package source. The runner makes no network requests. Keep all outputs on the work PC.

### Python 3.15 or missing ONNX Runtime

The runner automatically uses the bundled weights through NumPy when ONNX Runtime cannot be imported. A message about using the NumPy CPU fallback is expected. This path can be slower. Progress appears after the first image name and every ten thereafter. To select it explicitly, run `python scripts/plant_review.py --backend numpy`.

The NumPy backend is specific to the bundled export. It checks the model checksum against `surface.index.json` before reading weights. Custom models require ONNX Runtime. Developers changing the export must regenerate the index with `python bench/index_surface.py` and verify the architecture and outputs.

## Inputs and output

The runner reads `work/triage.csv` and `work/predictions.csv` from the existing project. Only rows with a unique filename in triage, a keep decision, and a valid existing box are eligible. Run from the same folder used during triage so relative paths resolve. Phone photos follow EXIF orientation. Check a few app overlays for rotation before interpreting votes.

Each run creates a fresh folder under `work/surface`. The original predictions and images stay unchanged. Open the printed `review.html` locally. Keep the photos subfolder beside it.

- The two views show exactly the same photo and scale. A and B swap randomly. Use full view to check context. Choose Tie for equally useful boxes, Neither if neither localizes the defect, and Unsure for ambiguous cases.
- Only proposed changes appear. The review cannot measure missed defects or the app's overall accuracy. The model will also respond to fasteners, lettering, reflections and edges. It has no knowledge of part specifications.
- Export votes before closing. Move the saved `votes.csv` beside that run's `key.csv`. Keep the key hidden until the review ends. Run `python scripts/tally_review.py "work/surface/RUN/votes.csv"` with the actual folder name.
- `audit.csv` records coverage and exclusions by row and box. `predictions.csv` in the new folder contains all proposals and carries through the app's other fields, including its original confidence and verdict. It is an experimental comparison file. Do not overwrite the source or use proposals for automatic rejection.

## Model

The model uses Meta's [DINOv2-small](https://huggingface.co/facebook/dinov2-small) weights with a new synthetic-damage classifier, a mirrored input and ONNX conversion. See DINOv2-LICENSE.txt. The classifier was trained on generated surfaces only. The decision rule uses a single dominant region inside the source box. It proposes a replacement only when the relative area is between 5% and 62% and at least 85% of the new box overlaps the original. Already tight boxes can get worse.
