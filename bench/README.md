# Box-accuracy benchmark on public data

Public datasets with pixel masks give exact reference boxes, so box methods can be
compared without anyone drawing boxes. Use only public data here, never company images.

## Datasets

| Dataset | Licence | Why | Download |
|---|---|---|---|
| MVTec AD 2 `sheet_metal` (also `can`) | CC BY-NC-SA 4.0 (research only) | Shiny textured metal, tiny scratches, 6 lighting conditions | https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2/downloads |
| VisA `pcb1`-`pcb4` | CC BY 4.0 | PCBs | https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar |
| MVTec AD (`metal_nut`, `screw`) | CC BY-NC-SA 4.0 (research only) | Machined metal parts | https://www.mvtec.com/company/research/datasets/mvtec-ad |

Put them under `bench_data/` (ignored by git).

## Setup

```
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # GPU; or .../whl/cpu
pip install transformers accelerate requests
```

## Pipeline

```
# 1. manifest: test images, reference boxes from masks, 4 fixed good reference images per part type
python bench/make_manifest.py --dataset mvtec2 --root bench_data/mvtec2 --categories sheet_metal --out bench_work/sheet_metal.jsonl

# 2. methods (each writes predictions jsonl)
python bench/trivial_boxes.py  --manifest bench_work/sheet_metal.jsonl --out bench_work/preds
python bench/anomaly_boxes.py  --manifest bench_work/sheet_metal.jsonl --out bench_work/preds            # DINOv2 few-shot map
python bench/run_vlm.py        --manifest bench_work/sheet_metal.jsonl --variant app --out bench_work/preds/vlm_app.jsonl
python bench/run_vlm.py        --manifest ... --variant select --candidates bench_work/preds/<dino>_calibrated.jsonl --out ...

# 3. box tightening (works on any predictions)
python bench/tighten_map.py --pred bench_work/preds/vlm_app.jsonl --maps bench_work/preds/<dino>_maps --rel 0.3
python bench/refine_sam.py  --manifest bench_work/sheet_metal.jsonl --pred bench_work/preds/vlm_app.jsonl

# 4. score
python bench/score.py --manifest bench_work/sheet_metal.jsonl --pred bench_work/preds/*.jsonl
```

`run_vlm.py` reads `VLM_BASE_URL`, `VLM_API_KEY`, `VLM_MODEL` from the environment
(Databricks: `https://<workspace-host>/serving-endpoints`, a personal access token,
the endpoint name). Never put a token in a file that is committed.

## Metrics

Per defective image, `union_iou` is the IoU between the union of predicted boxes and
the union of reference boxes. `mIoU` is its mean and `ACC@t` the share of images
with `union_iou >= t`, in the spirit of the MMAD-BBox benchmark (AD-Copilot, 2026).
Also reported: `mask_IoU` (boxes vs true defect pixels), `centre_hit`, one-to-one
`inst_R@0.5`, `looseness` (predicted area / reference area, 1 = right size),
`no_box` on defective images and `false_box` on good images.

Loose metrics flatter bad boxes: on `sheet_metal` a fixed box over the image centre
gets ACC@0.1 = 27% and a whole-image box "hits" every defect. Judge methods on
mIoU, ACC@0.5 and looseness, and always print the trivial baselines next to them.
