# Offline review of proposed box changes

## Independent search with background suppression

From the repository root with NumPy and OpenCV installed, run the following.

```powershell
git pull --ff-only origin main
python scripts/context_review.py
```

The script runs locally with the bundled weights and NumPy backend. It reads
`work/triage.csv` and `work/predictions.csv`. Each uniquely matched kept photo
with a valid app box appears once, including all its distinct app boxes.
The independent model never receives these coordinates. It compares visual
features in the interior and border, downweights background-like patches
and uses an extra crop for strong responses. A part near the edge may lose
signal. A strong response can be a reflection, marking or normal detail.

The comparison opens automatically. Reopen `work/context/<run>/compare.html`
in the same browser to resume. The right panel is the new candidate. Switch
the left between the previous full-image candidate, the app and the new
method before zoom. The two overlap filters show where the new box has zero
intersection with the named source. They identify disagreements only.
The script leaves the original CSVs alone. `index.csv` links cases to local
paths and normalized coordinates. Keep the page, previews and index private.

### Score a separate sample

Run `python scripts/context_review.py --all --blind` to start with boxes hidden.
This also includes uniquely named kept photos with no valid app boxes, even
when there is no matching prediction row. Confirm the names and orientation
match before interpreting missing detections. Use a representative sample,
including clean images. Reviewing only disagreements will bias the scores.

1. Stay on **All photos**. Drag around each defect, mark clean if verified,
   or skip an uncertain photo. Use the arrow keys to move between photos.
2. Choose **Show comparison** after marking. Green outlines show your references.
   The page scores the union of the boxes against the union of your marks
   using exact rectangle areas. The public benchmark uses a raster approximation.
   A missing prediction on a marked defect gets zero. Each method also shows
   how many marked-clean photos received boxes. The independent model returns
   at most one candidate, which can miss other defects.
3. Choose **Save aggregate scores** to save counts and scores across every
   reviewed photo. The file omits images, paths, IDs and coordinates.
   The browser attempts to save marks locally for this run. Browser restrictions,
   clearing storage or opening a different run may make marks unavailable.

## Earlier box tightening workflow

From the Visual-Ai project root with its Python environment active, run the following in PowerShell.

```powershell
git pull --ff-only origin main
python -m pip install -r requirements-review.txt
python scripts/plant_review.py --compare
```

If the existing environment already has NumPy and OpenCV, skip the pip step. Only installation needs a package source. The runner makes no network requests. Keep all outputs on the work PC.

### Python 3.15 or missing ONNX Runtime

The runner automatically uses the bundled weights through NumPy when ONNX Runtime cannot be imported. A message about using the NumPy CPU fallback is expected. This path can be slower. Progress appears after the first image name and every ten thereafter. To select it explicitly, run `python scripts/plant_review.py --backend numpy`.

The NumPy backend is specific to the bundled export. It checks the model checksum against `surface.index.json` before reading weights. Custom models require ONNX Runtime. Developers changing the export must regenerate the index with `python bench/index_surface.py` and verify the architecture and outputs.

## Inputs and output

The runner reads `work/triage.csv` and `work/predictions.csv` from the existing project. Only rows with a unique filename in triage, a keep decision, and a valid existing box are eligible. Run from the same folder used during triage so relative paths resolve. Phone photos follow EXIF orientation. Check a few app overlays for rotation before interpreting votes.

Each run creates a fresh folder under `work/surface`. The original predictions and images stay unchanged. Keep the photos subfolder beside both HTML files. Previews of all eligible images stay in this folder.

### Inspect all eligible boxes

The `--compare` flag opens `compare.html` locally. If the browser does not open, use the path printed in the terminal. The left panel shows the existing app box. The right panel switches between the strongest raw candidate across the whole photo and the final output after checks. A raw candidate can point to another feature entirely. The decision considers all strong candidates, so a different candidate can qualify. A photo with several original boxes appears once per box. Use Previous and Next or the arrow keys to navigate.

Even with zero proposed changes, each evaluated box appears on this page. The decision filter groups reasons for keeping the original. `candidates.csv` records the strongest raw candidate per case in normalized x0, y0, x1, y1 coordinates. It leaves those fields empty if no peak exists. The terminal prints aggregate decision counts.

### Compare independent and app-guided second passes

Run `python scripts/plant_review.py --focus` to open the extended comparison. This is a slower, optional experiment. It preserves the original decision logic in `predictions.csv`. Each eligible case has a source box because the viewer needs a comparison. The independent model uses only image pixels to choose its target. If a photo has several app boxes, the independent result for that photo repeats.

Use the middle dropdown to compare four views.

- **Independent second pass** starts at the strongest region in the whole photo. It can disagree with the app entirely.
- **Search near the app box** inspects the neighborhood of that specific app box. It can move, shrink or expand the box.
- **Strongest raw candidate** shows the independent model before the second pass.
- **Final output after checks** shows the existing conservative rule. The filter groups cases by this rule.

Both experimental passes inspect an area around their respective starting box, keeping the start if no nearby candidate qualifies. `focus.csv` contains both sets of experimental coordinates. A changed box can be worse. Neither pass determines whether the part should be rejected.

### Blind comparison of changes

For an unbiased vote, omit `--compare` and open `review.html` before viewing any labeled comparisons. This voting page only contains proposed changes.

- The two views show exactly the same photo and scale. A and B swap randomly. Use full view to check context. Choose Tie for equally useful boxes, Neither if neither localizes the defect, and Unsure for ambiguous cases.
- Only proposed changes appear. The review cannot measure missed defects or the app's overall accuracy. The model will also respond to fasteners, lettering, reflections and edges. It has no knowledge of part specifications.
- Export votes before closing. Move the saved `votes.csv` beside that run's `key.csv`. Keep the key hidden until the review ends. Run `python scripts/tally_review.py "work/surface/RUN/votes.csv"` with the actual folder name.
- `audit.csv` records coverage and exclusions by row and box. `predictions.csv` in the new folder contains all proposals and carries through the app's other fields, including its original confidence and verdict. It is an experimental comparison file. Do not overwrite the source or use proposals for automatic rejection.

## Model

The model uses Meta's [DINOv2-small](https://huggingface.co/facebook/dinov2-small) weights with a new synthetic-damage classifier, a mirrored input and ONNX conversion. See DINOv2-LICENSE.txt. The classifier was trained on generated surfaces only. The decision rule uses a single dominant region inside the source box. It proposes a replacement only when the relative area is between 5% and 62% and at least 85% of the new box overlaps the original. Already tight boxes can get worse.
