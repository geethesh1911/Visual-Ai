# Results log (public data only)

All numbers: CPU run, `facebook/dinov2-small`, 4 good reference images per part type
(+ rotations/flip), seed 0. mIoU / ACC@t use the union-of-boxes IoU per defective image.

## MVTec AD 2 `sheet_metal` (90 defective, 24 good; shiny textured metal, 6 lighting conditions)

| Method | mIoU | ACC@0.5 (95% CI) | looseness | note |
|---|---|---|---|---|
| fixed centre box | 0.057 | 0% | 12.6x | baseline |
| whole-image box | 0.039 | 0% | 50x | "hits" 100% of defects; shows why hit-rate is a bad metric |
| anomaly map 448px, peak rule | **0.203** | 16.7% (8.9-24.4) | 4.9x | |
| anomaly map 448px, calibrated | 0.140 | 7.8% | 0.75x | no box on 49% of defective, 0% false boxes on good |
| anomaly map 2x tiled, peak | 0.154 | 5.6% | 2.3x | higher resolution = noisier on texture: worse at *finding* |

Box tightening of simulated "right place, too loose" boxes:

| Input boxes | none | map 448 (rel 0.3) | map 2x tiled | SAM (crop, box prompt) |
|---|---|---|---|---|
| 2x too big (90 imgs) | 0.335 | 0.364 | **0.435** | - |
| 2x too big (30-img subset) | 0.390 | 0.487 | - | 0.479 (inst_R@0.5 0.05 -> 0.28) |
| 4x too big (90 imgs) | 0.129 | 0.306 | **0.329** | - |
| 4x too big (18-img subset) | 0.143 | 0.201 | - | 0.168 (looseness grows to 10x: SAM segments texture) |

By lighting (anomaly map 448, peak): regular 0.225, overexposed 0.218, underexposed 0.222,
shift_1/2/3 0.183 / 0.196 / 0.173. References were all regular lighting.

## VisA `pcb1-4` (200 defective, 100 good; 50 defective per board type)

| Method | mIoU | ACC@0.3 | ACC@0.5 (95% CI) | looseness |
|---|---|---|---|---|
| fixed centre box | 0.044 | 0% | 0% | 29x |
| anomaly map 448px, peak | **0.354** | 56.5% | **36.0%** (29.0-42.0) | 1.15x |
| anomaly map 448px, calibrated | 0.328 | 50.5% | 25.5% | 1.12x (no box 11.5%, false box 40%) |

Context: MMAD-BBox (AD-Copilot, 2026; different images, MVTec/VisA-based): Qwen2.5-VL-7B
ACC@0.5 13.4%, AD-Copilot-7B (industrial-tuned) 35.9%.

## Lessons

1. Loose metrics flatter bad boxes. Report mIoU, ACC@0.5 and looseness, with trivial baselines.
2. A box rule tuned on sheet_metal (0.4:3:median, mIoU 0.20 -> 0.28) did **not** transfer to
   VisA (0.354 -> 0.339). Rules must be validated on a second dataset.
3. Find coarse, tighten fine: low-res maps find defects better; high-res maps tighten better.
4. SAM helps boxes that are already close (2x) and hurts very loose ones (4x) on textured metal.
   The anomaly map is the safer tightener.
5. Reference/test lighting mismatch costs ~15-20% relative mIoU: references per part
   should cover several lighting conditions.
6. Qwen3-VL-2B on CPU: >10 min/image and repetitive box output. Local VLM tests need a GPU.

## Not yet run

GPT-5.2 / GPT-6.2 (needs an API token): `app`, `int1000`, `grid`, `zoom`, `select` variants,
and VLM boxes + map tightening.
