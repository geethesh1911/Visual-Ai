# Metal defect boxes | December 2026

## Single-image background suppression and selective zoom

The offline comparison uses visual similarity to the border and interior to reduce
the prominence of likely background features. This experiment draws on the
background-discovery idea in [FOUND](https://openaccess.thecvf.com/content/CVPR2023/papers/Simeoni_Unsupervised_Object_Localization_Observing_the_Background_To_Discover_Objects_CVPR_2023_paper.pdf).
It uses a different estimator. It averages mirrored DINOv2 block 9 features,
projects each patch along the difference of the two means and retains at least
20% of the original contrast. A response of at least 5 on the original logit
scale after weighting triggers the crop pass. This threshold controls zoom only.

On the existing MPDD test split, 221 photos contain defects. This split has
been evaluated in previous iterations. All four variants below use zero reference images.

| Candidate | Mean IoU | Photos at IoU ≥ 0.5 | Clean photos with boxes |
|---|---:|---:|---:|
| Original | 0.3322 | 74 | 134/134 |
| Original plus zoom | 0.3525 | 84 | 134/134 |
| Background suppression | 0.3346 | 73 | 134/134 |
| Background suppression plus selective zoom | 0.3626 | 85 | 134/134 |

The paired 95% bootstrap interval for mean gain over the original plus zoom
was −0.0081 to +0.0280. The result remains uncertain. Tubes gained from
0.3678 to 0.4671 while black brackets fell from 0.2480 to 0.1777.
For the 37 photos with at least one defect center within the outer 20% of
either axis, mean IoU fell from 0.1021 to 0.0883. The experiment targets
localization on suspected defects. Using it to reject parts would flag all clean examples.

### Stress test

Each defective photo got a band one quarter of the original short dimension
on one side. The plain control uses gray. The clutter version adds strokes,
a stripe and a square pattern in the band. No original pixels were covered.
Both variants rescale the same way when fed into the network.

| Band | Original plus zoom mIoU | New mIoU | Centers in added band, previous → new |
|---|---:|---:|---:|
| Plain | 0.3091 | 0.3352 | 5 → 0 |
| Clutter | 0.1725 | 0.3208 | 153 → 23 |

These are synthetic distractions at the edge of the frame. This design
favors methods with a border prior. In-frame labels, fixtures and specular
highlights remain separate failure modes. The counts describe 221 public
photos per condition. They do not measure performance on production photos.

Run after generating the manifests and classifier weights described below.

```powershell
$test = "bench_work/mpdd.test.jsonl"
$head = "bench_work/forge/head500.safetensors"
python bench/context_bench.py --manifest $test --weights $head --out bench_work/context-eval
python bench/context_scores.py $test bench_work/context-eval
python bench/context_stress.py $test bench_work/clutter-test
$pairs = "bench_work/clutter-test/paired.jsonl"
python bench/context_bench.py --manifest $pairs --weights $head --out bench_work/clutter-test
python bench/context_scores.py $pairs bench_work/clutter-test
```

## What improved

On the [MPDD metal parts dataset](https://github.com/stepanje/MPDD), the new four-reference method raised mean box overlap from **0.3764 to 0.4221**. The number of defective photos that reached 0.5 overlap went from **109 to 129 of 282**. The new single-photo method more than doubled the score of the earlier local method that needed no references. It remains weak on brackets.

These methods locate a candidate when a defect is already suspected. Both always returned a box on **all 176 clean MPDD photos**. A real inspection system would need a separate decision about whether a defect exists. The work-PC experiment only suggests revisions to boxes the app has already drawn.

### Reserved MPDD results

The development split contains 61 defective and 42 clean images. The held-out split has 221 defective and 134 clean images. It includes the earlier 30-image bracket challenge. The split was made at image level within categories and labels. Earlier work used the full dataset. This is a holdout for this round of development, with no guarantee that physical parts or product categories are unseen.

| Method | Good references | Mean IoU | Images ≥ 0.5 IoU | Instance recall ≥ 0.5 |
|---|---:|---:|---:|---:|
| Previous within-image method, k=5 | 0 | 0.1451 | 12.7% | 8.5% |
| New single-photo method | 0 | **0.3322** | **33.5%** | **23.7%** |
| Previous DINOv2-base | 4 | 0.3707 | 39.4% | 28.1% |
| DINOv2-base with lighting variants | 4 | 0.3674 | 38.5% | 28.4% |
| Combined model | 4 | **0.4118** | **45.7%** | **33.9%** |

The 95% paired bootstrap interval for the single-photo mean gain was +0.137 to +0.239. Against the previous DINOv2-base run, the combined model gained +0.041 with interval +0.019 to +0.064. It improved 129 images, tied on 12 and regressed on 80. These intervals describe variation across benchmark photos. They do not estimate the effect of moving to a new plant.

The scorer rasterizes the union of all predicted boxes and all mask-derived reference boxes on a 512 × 512 grid. Each defective image gets one IoU. The threshold metric counts how many images have IoU of at least 0.5. Instance recall separately counts one-to-one matches to individual defects. All methods had to cover the full manifest. Intervals used 10,000 paired draws.

### Full MPDD comparison

The full set includes development images. It is shown for comparison with prior runs.

| Part | Defective photos | Previous four-reference IoU | New four-reference IoU | New single-photo IoU |
|---|---:|---:|---:|---:|
| Black bracket | 47 | 0.259 | 0.307 | 0.112 |
| Brown bracket | 51 | 0.067 | 0.085 | 0.051 |
| White bracket | 30 | 0.233 | 0.236 | 0.185 |
| Connector | 14 | 0.502 | 0.553 | 0.145 |
| Plate | 71 | 0.586 | 0.653 | 0.689 |
| Tubes | 69 | 0.507 | 0.566 | 0.401 |
| All | 282 | **0.376** | **0.422** | **0.326** |

The earlier within-image baseline scored 0.141 on all 282. On the 30-bracket challenge the combined model scored 0.241 and the single-photo model scored 0.157. The prior one-reference Gemini score was 0.432 on those 30. Its zero-reference score was 0.305 on 29. Those are historical values from [RESULTS.md](RESULTS.md). No endpoint calls were made. No brown bracket reached 0.5 IoU with either new model. A wrong shape or missing feature often needs a specification or a known-good part to interpret.

## What the work-PC kit tests

The review tool uses the single-photo network and a conservative rule for suggesting a smaller box. Each accepted input is processed locally. See [the instructions](../scripts/PLANT_REVIEW.md).

To isolate box tightening, the original benchmark script expanded each reference box around the correct location and jittered its center by up to 15% of the original width and height. Results below cover the 221 reserved defective images.

| Starting box | Input IoU | Revised IoU | Paired 95% interval for change |
|---|---:|---:|---:|
| Already exact, no jitter | 1.000 | 0.979 | −0.037 to −0.008 |
| Twice the width and height | 0.278 | 0.363 | +0.064 to +0.107 |
| Four times the width and height | 0.124 | 0.237 | +0.086 to +0.143 |

For 2× boxes, 69 images changed. Of these, 65 improved and 4 regressed. Tubes contributed 29 of the 38 revised images above 0.5 IoU. These are artificial inputs with a known defect nearby. The experiment says little about an app that points at the wrong object or draws boxes on clean parts. Already accurate boxes can deteriorate.

On the work PC, review all suggestions with A/B order hidden, record ties, misses and uncertainty, and report what fraction of original boxes changed. A preference rate measures reviewer preference. Measuring plant IoU still needs independent tight boxes. Keep the app's original outputs available. Treat a high rate of neither or unsure as evidence to inspect the input, the proposed defect and the inspection criteria before adjusting box geometry.

## Separate sheet-metal experiment

A small encoder-decoder trained on generated scratches over four clean training photos. It joined nearby predicted fragments and fell back to the previous calibrated method if no long scratch was found. It used the same four references as the baseline. This specialist stays out of the plant kit.

[The MVTec AD 2 paper](https://link.springer.com/article/10.1007/s11263-026-02743-0) explains the lighting changes. Here 90 defective photos represent just 15 scene IDs. The first six IDs were used for development. Six lighting variants of a scene stayed together. Confidence intervals resampled scene IDs.

| Split | Mean IoU, old → new | Images ≥ 0.5, old → new | Clean views flagged |
|---|---:|---:|---:|
| Nine reserved defective scenes | 0.148 → 0.232 | 13.0% → 11.1% | 0 → 2 of 12 |
| Full public split | 0.256 → 0.335 | 20.0% → 20.0% | 0 → 2 of 24 |

The reserved mean gain interval was +0.024 to +0.153. Individual defect recall went from 4.5% to 9.0% on reserved scenes. The added false boxes and weak threshold results limit its usefulness.

## How the model works

[CutPaste](https://arxiv.org/abs/2104.04015) provided a starting point for synthetic damage. [AnomalyDINO](https://arxiv.org/abs/2405.14529) motivated keeping patch matching as a separate baseline. [MuSc](https://arxiv.org/abs/2401.16753) compares unlabeled photos with one another. For a plant with many unique parts, this experiment instead focused on operating from one photo.

The new classifier used 4,000 procedurally generated 392 × 392 training samples with random edges, round features, shading, grain, streaks and irregular spots. It learned from simulated masks. The [DINOv2-small](https://huggingface.co/facebook/dinov2-small) backbone stayed frozen. The head combines normalized patch features from layers 6, 9 and 12 with their deviation from the image mean. Inference averages logits from a photo and its mirror. The single-photo decoder thresholds at 30% of peak above median and chooses the strongest component. For four references, the decoder combines 35% of that normalized map with 65% of a normalized DINOv2-base map with lighting variants and thresholds at 40% of the combined peak. These settings were selected using development results.

The plant model uses 448 × 448 input. The public MPDD photos are square. Perspective, glare, significant aspect-ratio changes and clutter on phone images remain open risks. A generated scratch can look like a harmless machining mark.

## Reproduction

Run from the repository root with the public datasets under `bench_data`. The benchmark uses PyTorch, Transformers, safetensors, OpenCV, NumPy and pandas. Export also uses ONNX and ONNX Runtime. The commands assume a local copy of facebook/dinov2-base in bench_work/dinov2-base. With existing cached maps, only the last three commands are required.

```powershell
$b = "bench"
python $b/make_manifest.py --dataset mvtec2 --root bench_data/mvtec2 --categories sheet_metal --out bench_work/sheet_metal.jsonl
python $b/make_manifest.py --dataset mpdd --root bench_data/metal/MPDD --out bench_work/mpdd.jsonl
python $b/make_subsets.py --mpdd bench_work/mpdd.jsonl
python $b/split_metal.py bench_work/mpdd.jsonl --challenge bench_work/mpdd60.jsonl
python $b/split_metal.py bench_work/sheet_metal.jsonl
python $b/self_ref_map.py --manifest bench_work/mpdd.jsonl --out bench_work/self
python $b/anomaly_boxes.py --manifest bench_work/mpdd.jsonl --model bench_work/dinov2-base --out bench_work/repro --tag plain
python $b/anomaly_boxes.py --manifest bench_work/mpdd.jsonl --model bench_work/dinov2-base --out bench_work/repro --tag base --light-aug
python $b/anomaly_boxes.py --manifest bench_work/sheet_metal.jsonl --out bench_work/repro --light-aug
python $b/forge.py --out bench_work/forge
python $b/forge_maps.py --weights bench_work/forge/head500.safetensors --manifest bench_work/mpdd.jsonl --out bench_work/f448 --flip
python $b/scratch.py --manifest bench_work/sheet_metal.jsonl --out bench_work/scratch
python $b/loosen_boxes.py --manifest bench_work/mpdd.jsonl --scale 1 --jitter 0 --out bench_work/input1.jsonl
foreach ($s in 2,4) { python $b/loosen_boxes.py --manifest bench_work/mpdd.jsonl --scale $s --out "bench_work/input$s.jsonl" }
python $b/measure_metal.py --dataset mpdd
python $b/measure_metal.py --dataset sheet_metal
python $b/inspect_metal.py --out public-results.html
```

The trained head is in `bench_work/forge/head500.safetensors`. Retraining on different hardware can vary slightly. The supplied ONNX export was checked against PyTorch and the zipped runner was exercised with public fixtures. The four test votes used to check tallying were simulated. No plant votes or plant accuracy figures are available.
