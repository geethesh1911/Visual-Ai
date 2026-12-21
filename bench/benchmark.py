"""Run paired single-photo localization variants on the same benchmark images."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from train import Encoder, Head
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from boxes import context_map, contextualize, peaks, proposals
from score import read, report


def pair(image, boxes, side, rng):
    h, w = image.shape[:2]
    pad = min(h, w) // 4
    left, right, top, bottom = [pad if i == side else 0 for i in range(4)]
    base = np.full((h + top + bottom, w + left + right, 3), 115, "uint8")
    base[top : top + h, left : left + w] = image
    stress = base.copy()
    band = np.full((pad, w if side >= 2 else h, 3), 115, "uint8")
    length = band.shape[1]
    for _ in range(9):
        x, y = rng.integers(0, length), rng.integers(0, pad)
        cv2.line(
            band,
            (x, y),
            (x + int(rng.integers(-100, 100)), y + 80),
            (220, 220, 220),
            int(rng.integers(1, 5)),
            cv2.LINE_AA,
        )
    cv2.line(band, (0, pad // 3), (length, pad // 2), (20, 200, 245), pad // 5)
    size = pad // 2
    x = int(rng.integers(0, length - size))
    y = pad // 4
    tag = rng.integers(0, 2, (17, 17), dtype="uint8") * 255
    band[y : y + size, x : x + size] = cv2.resize(tag, (size, size), interpolation=cv2.INTER_NEAREST)[
        :, :, None
    ]
    if side < 2:
        start = 0 if left else w
        stress[:, start : start + pad] = band.transpose(1, 0, 2)
    elif top:
        stress[:pad] = band
    else:
        stress[h:] = band
    assert np.array_equal(stress[top : top + h, left : left + w], image)

    def convert(b):
        x, y, u, v = b
        return [
            (left + x * w) / base.shape[1],
            (top + y * h) / base.shape[0],
            (left + u * w) / base.shape[1],
            (top + v * h) / base.shape[0],
        ]

    return base, stress, [convert(b) for b in boxes], convert([0, 0, 1, 1])


def stress_cases(items, folder):
    """Make a control and a cluttered border for each defective image."""
    out = folder / "pairs"
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    rng = np.random.default_rng(92)
    for i, it in enumerate(it for it in items if it["label"] == "anomaly"):
        im = cv2.imread(it["image"])
        if im is None:
            raise FileNotFoundError(it["image"])
        plain, stress, boxes, roi = pair(im, it["gt_boxes"], i % 4, rng)
        for key, view in [("plain", plain), ("clutter", stress)]:
            path = out / f"{key}-{i}.png"
            if not cv2.imwrite(str(path), view):
                raise IOError(path)
            cases.append(
                dict(
                    it,
                    id=key + "/" + it["id"],
                    gt_boxes=boxes,
                    image=str(path),
                    roi=roi,
                    height=view.shape[0],
                    width=view.shape[1],
                    mask=None,
                )
            )
    (folder / "paired.jsonl").write_text("".join(json.dumps(item) + "\n" for item in cases))
    return cases


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stress", action="store_true", help="Run paired synthetic edge clutter tests.")
    parser.add_argument(
        "--reference-maps", type=Path, help="Include fusion with cached good-reference maps."
    )
    args = parser.parse_args()
    if args.stress and args.reference_maps:
        parser.error("Reference maps are only aligned to the original photos.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = Encoder().eval().to(device)
    head = Head()
    head.load_state_dict(load_file(args.weights))
    head = head.eval().to(device)

    def forward(im):
        rgb = cv2.resize(im, (448, 448), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        x = torch.from_numpy(np.stack([rgb, rgb[:, ::-1]])).to(device)
        features = enc(x)
        m = head(features)[:, 0]
        tokens = features[:, 384:768]
        grid = ((tokens[0] + tokens[1].flip(-1)) / 40).permute(1, 2, 0)
        return ((m[0] + m[1].flip(-1)) * 0.5).cpu().numpy(), grid.cpu().numpy()

    def infer(im):
        return peaks(forward(im)[0])

    items = read(args.manifest)
    if args.stress:
        items = stress_cases(items, args.out)
    outputs = {k: [] for k in ("raw", "focused", "seed", "result")}
    if args.reference_maps:
        outputs["fusion"] = []
    for i, it in enumerate(items, 1):
        image = cv2.imread(it["image"])
        if image is None:
            raise ValueError(it["id"])
        m, grid = forward(image)
        result = proposals(image, m, contextualize(m, context_map(grid)), infer, app_boxes=[])
        if args.reference_maps:
            reference = np.load(args.reference_maps / (it["id"].replace("/", "__") + ".npy"))
            fused = peaks(m, reference)
            result["fusion"] = fused[0][1] if fused else None
        for k, lines in outputs.items():
            b = result[k]
            lines.append(json.dumps(dict(id=it["id"], boxes=[b] if b else [])))
        if i % 25 == 0:
            print(i, len(items), flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    for k, lines in outputs.items():
        (args.out / (k + ".jsonl")).write_text("\n".join(lines) + "\n")

    report(items, args.out, outputs.keys())


if __name__ == "__main__":
    main()
