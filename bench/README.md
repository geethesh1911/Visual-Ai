# Localization benchmark

Run commands from the repository root. The offline regression tests use NumPy and OpenCV.

```powershell
python bench/test_review.py
```

## Reproduce the comparison

Use the [MPDD dataset](https://github.com/stepanje/MPDD) and a separate environment with PyTorch, Transformers, safetensors, NumPy and OpenCV. The encoder uses `facebook/dinov2-small`. Training uses generated surfaces.

```powershell
python bench/data.py --dataset mpdd --root bench_data/metal/MPDD --out bench_work/mpdd.jsonl --split
python bench/train.py --out bench_work/weights
$test = "bench_work/mpdd.test.jsonl"
$weights = "bench_work/weights/head500.safetensors"
python bench/benchmark.py --manifest $test --weights $weights --out bench_work/results
python bench/benchmark.py --manifest $test --weights $weights --out bench_work/clutter --stress
```

Each run saves predictions and prints paired scores. To rescore saved predictions, run `python bench/score.py $test bench_work/results`. For clutter, use `bench_work/clutter/paired.jsonl` as the manifest.

## Results

The existing split has 221 defective photos and 134 clean photos. Mean IoU measures the overlap between the unions of predicted and reference boxes on a 512 × 512 grid. The same images have been used for earlier comparisons.

| Method | Mean IoU | Photos at IoU ≥ 0.5 |
| --- | ---: | ---: |
| Full image | 0.3322 | 74 |
| Full image with zoom | 0.3525 | 84 |
| Background suppression | 0.3346 | 73 |
| Background suppression with selective zoom | 0.3626 | 85 |

The paired 95% interval for the mean gain over full-image zoom spans −0.0081 to +0.0280. Every method drew a box on all 134 clean images. These results describe candidate locations only.

The stress test adds a band beside each original photo. With synthetic markings in the band, selective zoom put 23 box centers there versus 153 for full-image zoom. The design favors methods that downweight borders. Real defects near the frame can lose signal.

## Optional reference model and export

Use `bench/references.py` with `--tag base --light-aug --model facebook/dinov2-base` and the same manifest to generate reference maps. Supply the resulting `base_maps` folder to `benchmark.py --reference-maps` for the four-reference comparison.

With ONNX and ONNX Runtime installed, `python bench/export_surface.py --weights $weights --out bench_work/surface.onnx` exports the network, checks its output against PyTorch and writes the matching NumPy index. Keep the model and index together.
