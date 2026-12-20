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

## Round 2: real VLMs (Databricks trial endpoints) and finder variants

Real VLM boxes, then anomaly-map tightening (PCB: 60 defective, 15 per board; sheet metal: 90).
VLM prompt = target + 1 good reference, boxes as 0-1 floats, unless noted.

| Method | PCB mIoU | PCB ACC@0.5 | Metal mIoU | Metal ACC@0.5 |
|---|---|---|---|---|
| fixed centre box | 0.044 | 0% | 0.057 | 0% |
| Llama 4 Maverick | 0.174 | 6.7% | 0.141 | 1.1% |
| Maverick + map tightening | **0.257** | **21.7%** | **0.194** | **8.9%** |
| Maverick, no reference image | 0.193 | 15.0% | - | - |
| Maverick, 0-1000 integer coordinates | 0.098 | 3.3% | - | - |
| Gemma 3 12B | 0.007 | 0% | 0.002 | 0% |
| anomaly map alone (peak) | **0.357** | **38.3%** | 0.203 | 16.7% |

- Map tightening improves a real VLM's boxes on both datasets (mIoU +0.08 / +0.05,
  ACC@0.5 x3 / x8). Confirms the simulated-loose-box result.
- But the anomaly map alone still beats VLM + tightening: the VLM's *location* is the
  weak link, not only its box size. -> next: VLM as the judge of map candidates (`select`).
- Gemma 3 12B returns well-formed boxes in the wrong places (cannot localise).
- Integer 0-1000 coordinates hurt Maverick; normalized floats are better for it.

Finder variants (anomaly map, both full test sets):

| Variant | PCB mIoU (peak / calibrated) | Metal mIoU (peak / calibrated) | verdict |
|---|---|---|---|
| baseline (last layer, rotations) | 0.354 / 0.328 | 0.203 / 0.140 | |
| mid layers 6+9 | 0.278 / 0.363 | 0.123 / 0.102 | worse -> dropped |
| + lighting variants of references | 0.352 / 0.334 | **0.255 / 0.256** | **keep** |

Lighting variants of the good references (gamma 0.5/2.0, contrast 0.6/1.5): on shiny metal,
calibrated ACC@0.5 7.8% -> 20.0% with still 0% false boxes on good images, peak looseness
4.9x -> 1.0x; neutral on PCB. Cheap, no training, and aimed at varying light.

## Round 3: hybrid confirmation and first Gemini results

Hybrid (anomaly map proposes up to 5 boxes, Maverick picks), all 200 defective PCB images,
paired bootstrap vs always taking the map's top box: mIoU +0.030 (95% CI +0.004..+0.055) but
ACC@0.5 -0.040 (-0.080..-0.005). On sheet metal, keeping all 5 candidates (0.344) beats
Maverick's pick (0.320). -> with a weak VLM the hybrid is a trade-off, not a win.

Paired-bootstrap confirmed gains: map tightening of Maverick boxes on metal (mIoU +0.053,
CI +0.031..+0.076); lighting variants of references on metal (calibrated, mIoU +0.116,
CI +0.078..+0.158).

Gemini (free API, `yx1000` = Gemini's native [ymin,xmin,ymax,xmax] 0-1000 format), PCB,
**small samples from pcb1-pcb2 only** (free-tier quota):

| Same images | n | mIoU | ACC@0.5 | 
|---|---|---|---|
| gemini-robotics-er-2-preview | 30 | **0.588** | **66.7%** |
| ... + map tightening | 30 | 0.491 | 56.7% |
| gemini-3.8-flash | 13 | **0.617** | **84.6%** |
| anomaly map (light, peak) | 30 | 0.358 | 40.0% |
| Maverick hybrid (select) | 30 | 0.424 | 33.3% |
| Maverick alone | 30 | 0.165 | 3.3% |

- A strong grounding model beats every pipeline trick by a wide margin: model choice is the
  biggest lever. Measuring the production model (GPT-5.2) is the top priority
  (`bench/run_gpt_kit.ps1`).
- Map tightening *hurts* already-tight boxes: tighten only boxes that are loose.

Finder: larger DINOv2-base alone helps metal as much as lighting variants (calibrated
mIoU 0.140 -> 0.247), but the two do not stack: base+light vs small+light is a tie on
both datasets (paired CIs span 0). Chosen finder: **dinov2-small + rotations + lighting
variants** (cheapest of the equals). CLAHE: mixed (helps one dataset, hurts the other) -> dropped.

Tiling (`tiles`: wide metal image cut into overlapping square tiles, each asked separately),
Maverick, 90 metal images, vs no-reference single image: mIoU 0.138 -> 0.106, ACC@0.5
12.2% -> 3.3% (paired CI -0.156..-0.022). Per-defect recall rose (0.044 -> 0.101), but the
model boxes something on almost every tile (looseness 6.2x). Negative result: tiling needs
a model that reliably answers "no defect here".

## Side finding: the anomaly map as a defect / no-defect gate

Image score = map peak minus map median. Good vs defective test images:

| Dataset | Variant | AUROC | false alarms on good at 90% defect recall |
|---|---|---|---|
| sheet_metal (90 defective / 24 good) | dinov2-small | 0.869 | 50% |
| | small + lighting variants | 0.901 | 54% |
| | **dinov2-base** | **0.947** | **12%** |
| VisA PCB (200 / 100) | dinov2-small | 0.830 | 45% |
| | small + lighting variants | 0.833 | 41% |
| | **dinov2-base** | **0.844** | **35%** |

Only 24 good metal images, so the metal numbers are rough. Suggests a cheap gate before
the VLM could cut false alarms substantially; worth testing on company images.

## Higher resolution and larger feature models (GPU sweep, sheet_metal)

The anomaly-map finder now runs on a GPU when one is available (same boxes as on CPU,
checked on 5 images). Sheet metal, 90 defective images, lighting variants on:

| Finder | peak mIoU | calibrated mIoU | calibrated ACC@0.5 |
|---|---|---|---|
| **dinov2-small, 448 px (chosen)** | **0.255** | **0.256** | **20.0%** |
| dinov2-small, 672 px | 0.214 | 0.206 | 16.7% |
| dinov2-small, 896 px | 0.175 | 0.144 | 6.7% |
| dinov2-large, 448 px | 0.160 | 0.153 | 10.0% |

Negative result: more pixels and a larger model both make the map *worse* on this
texture (fine grain and lighting become "anomalies"), consistent with the tiling result.
The finder is not limited by compute; no reason to move it to a bigger GPU.

## MPDD: real metal parts (brackets, connector, plate, tubes)

MPDD (Jezek et al. 2021, CC BY-NC-SA 4.0): six metal parts photographed at varying
positions and lighting, 282 defective / 176 good test images, defect masks. Closer to
machined parts than a flat sheet. Median defect box 0.5% of the image.

Box accuracy, all 282 defective images (peak rule: the image is known to be defective):

| Method | mIoU | ACC@0.3 | ACC@0.5 | looseness |
|---|---|---|---|---|
| centre box (trivial) | 0.135 | 19.1% | 9.6% | 14.4x |
| whole image (trivial) | 0.081 | 12.4% | 0.7% | 57x |
| dinov2-small + lighting variants | 0.351 | 52.1% | 36.5% | 1.35x |
| dinov2-base | **0.376** | **57.4%** | **38.7%** | 1.32x |

Per part (dinov2-base): tubes 0.51 / 58%, metal_plate 0.59 / 65%, connector 0.50 / 79%,
bracket_black 0.26 / 15%, bracket_white 0.23 / 17%, bracket_brown 0.07 / 0%
(bracket_brown defects are bends and wrong parts, i.e. shape changes, not surface marks).

Defect / no-defect gate (map peak minus median, per part since each part has its own
references): tubes AUROC 0.95 (6% false alarms at 90% recall), metal_plate 1.00 (0%),
connector 0.93-0.95, brackets 0.59-0.79. The map is strong on surface defects of a part
shown in a consistent pose, weak where pose varies and only 4 good references exist.

### How many good reference photos per part? (MPDD, small + lighting variants, peak rule)

| Good references | mIoU | ACC@0.5 |
|---|---|---|
| 0 (zero-reference map, below) | 0.141 | 11.0% |
| **1** | **0.300** | **30.1%** |
| 2 | 0.332 | 33.7% |
| 4 | 0.351 | 35.5% |
| 8 | 0.375 | 39.7% |
| 16 | 0.374 | 38.7% |
| centre box (trivial) | 0.135 | 9.6% |

One good photo of the part gets ~80% of the benefit; gains flatten after ~8.

Similar-part references do not substitute: MPDD brackets scored with another bracket's
good photos (black->white->brown->black) get mIoU 0.019 / ACC@0.5 0% vs 0.161 / 10.2% with
their own photos (216 images). Caveat: the three brackets also differ in colour/finish.
References must be the same part.

### Zero-reference map (negative result)

`bench/self_ref_map.py`: each patch scored against the other patches of the *same* image
(k-th nearest, k = 1/5/20), for parts with no good photo at all. Best variant: MPDD mIoU
0.141 / ACC@0.5 11.0%, sheet metal 0.082 / 0% -- no better than a centre box. Within one
photo, part edges, holes and background are as "unusual" as a defect. Dropped: with no
reference photo, localisation has to come from the VLM.

### Gemini robotics-ER-2 with 1 good reference photo, MPDD brackets (first 30 images)

Free-tier quota stopped the run after 30 of mpdd60 (the three brackets, 10 each).
Prompt: `yx1000` (Gemini's native box format) with the default `--n-ref 1`: one good photo
of the same part, then the test image. (Corrected: first logged as zero-reference.) Same 30 images:

| Method | mIoU | ACC@0.5 (95% CI) | no box |
|---|---|---|---|
| centre box (trivial) | 0.007 | 0% | 0% |
| dinov2-base map, 4 good refs | 0.185 | 13.3% (3-23%) | 0% |
| dinov2-small + lighting, 4 good refs | 0.186 | 13.3% (3-27%) | 0% |
| **Gemini robotics-ER-2, 1 ref** | **0.432** | **50.0% (33-67%)** | 33% |
| Gemini robotics-ER-2, 0 refs (`--n-ref 0`, 29 of the 30) | 0.305 | 37.9% (21-55%) | 34% |

Per bracket (Gemini vs base map, mIoU): black 0.53 vs 0.25, white 0.76 vs 0.23,
brown 0.005 vs 0.07. Gemini returns no box on 9/10 brown brackets: those defects are
bends and wrong parts (shape changes), which it does not treat as a box-able mark.

First case where a VLM clearly beats the reference map on metal (CIs do not overlap),
with fewer reference photos (1 vs 4). With no reference photo at all it still beats the
map (0.305 vs 0.185); one good photo of the part adds a lot (0.305 -> 0.432). Caveats: n=30, brackets only; MPDD is public, so exposure in
pre-training cannot be ruled out. Remaining 30 (connector, plate, tubes) and sm90 run
as quota allows.

## Mark removal (scripts/remove_marks.py), synthetic test

18 MPDD defect images (3 per part) with drawn circles around the defect, "NOT OK" text and
arrows in red / green / blue / yellow, saved as JPEG (`bench/marks_make_test.py`, scored by
`bench/marks_eval.py`). Detection = thin strokes whose colour differs from the local
background, line-shaped (small spots are never erased: they may be the defect), plus a
looser pass at stroke edges; fill = LaMa (big-lama, CPU ~3 s/image).

| | value |
|---|---|
| ink pixels found | 77% (100% on most images; misses are green ink on MPDD's green screen, blue ink on a blue part) |
| false mark pixels | 0.8% of the image |
| PSNR of the marked area vs the unmarked original | 11.7 dB with marks -> 24.8 dB cleaned |
| pixels outside the mask changed | 0 (by construction) |
| drawn circle found, defect centre inside it | 44% (8 of 18) |

Fixes found on the way: colour alone fails on coloured backgrounds (compare with the local
background); a max-width test drops whole letters (use mean width = 2*area/perimeter);
small unmasked holes inside letters seed the fill with ink colour (fill enclosed gaps).
Not yet tested on real plant images. Human review (`--review`) is meant to catch the rest.

## Not yet run

GPT-5.2 / GPT-6.2 (needs an API token): `app`, `int1000`, `grid`, `zoom`, `select` variants,
and VLM boxes + map tightening.
