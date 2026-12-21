"""CPU inference for the bundled DINOv2-small model using NumPy and OpenCV."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from boxes import context_map, contextualize, peaks, proposals

MODEL = Path(__file__).resolve().parents[1] / "model" / "surface.onnx"


def rgb_input(image):
    small = cv2.resize(image, (448, 448), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)


def _weights(model):
    index = json.loads(Path(model).with_suffix(".index.json").read_text(encoding="utf8"))
    data = Path(model).read_bytes()
    if hashlib.sha256(data).hexdigest() != index["sha256"]:
        raise ValueError("Expected model/surface.onnx and its matching index.")
    # Protobuf fields need not be 4-byte aligned. Copy for efficient BLAS access.
    return {
        key: np.frombuffer(data, "<f4", count=int(np.prod(shape)), offset=offset).copy().reshape(shape)
        for key, (offset, shape) in index["weights"].items()
    }


def _gelu(x):
    # Normal CDF via the Abramowitz & Stegun 7.1.26 approximation for erf.
    a = np.abs(x) * np.float32(0.7071067811865476)
    t = 1 / (1 + 0.3275911 * a)
    poly = (
        (((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592
    ) * t
    return 0.5 * (x + np.abs(x) * (1 - poly * np.exp(-a * a)))


def _norm(x, weights, prefix):
    delta = x - x.mean(-1, keepdims=True)
    rms = np.sqrt((delta * delta).mean(-1, keepdims=True) + 1e-6)
    return delta / rms * weights[prefix + ".weight"] + weights[prefix + ".bias"]


def _block(x, w, layer):
    key = f"layer.{layer}."

    def linear(tokens, name):
        return tokens @ w[key + name + ".weight"] + w[key + name + ".bias"]

    y = _norm(x, w, key + "norm1")
    # Six attention heads each see the class token plus a 32 by 32 grid.
    q, k, v = (
        linear(y, "attention." + name + "_proj").reshape(1025, 6, 64).transpose(1, 0, 2)
        for name in "qkv"
    )
    att = q @ k.transpose(0, 2, 1)
    att -= att.max(-1, keepdims=True)
    att *= 0.125
    np.exp(att, out=att)
    att /= att.sum(-1, keepdims=True)
    y = (att @ v).transpose(1, 0, 2).reshape(1025, 384)
    x = x + linear(y, "attention.o_proj") * w[key + "layer_scale1.lambda1"]
    y = _gelu(linear(_norm(x, w, key + "norm2"), "mlp.fc1"))
    return x + linear(y, "mlp.fc2") * w[key + "layer_scale2.lambda1"]


class SurfaceNumpy:
    def __init__(self, model=MODEL):
        w = self.w = _weights(model)
        grid = w["grid_position"].reshape(37, 37, 384)
        resized = np.stack(
            [
                cv2.resize(channel, (32, 32), interpolation=cv2.INTER_CUBIC)
                for channel in grid.transpose(2, 0, 1)
            ],
            axis=-1,
        )
        self.position = resized.reshape(1024, 384)
        self.cls = (w["net.0.model.embeddings.cls_token"] + w["cls_position"]).reshape(1, 384)

    def _view(self, rgb, with_tokens=False):
        w = self.w
        image = (rgb.astype("f") / 255 - w["net.0.mean"]) / w["net.0.std"]
        patches = image.reshape(32, 14, 32, 14, 3).transpose(0, 2, 4, 1, 3).reshape(1024, -1)
        proj = "net.0.model.embeddings.patch_embeddings.projection."
        x = patches @ w[proj + "weight"].reshape(384, -1).T + w[proj + "bias"]
        x = np.concatenate([self.cls, x + self.position])
        features = []
        for i in range(12):
            x = _block(x, w, i)
            if i in (5, 8, 11):
                features.append(x[1:] / np.linalg.norm(x[1:], axis=-1, keepdims=True))

        y = np.concatenate(features, axis=1) * 20
        y = y @ w["net.1.conv.weight"][:, :, 0, 0].T + w["net.1.conv.bias"]
        y = np.concatenate([y, y - y.mean(0)], axis=1)
        bn = "net.1.decode.0."
        y = (y - w[bn + "running_mean"]) / np.sqrt(w[bn + "running_var"] + 1e-5)
        y = _gelu(y * w[bn + "weight"] + w[bn + "bias"])
        padded = np.pad(y.reshape(32, 32, 192), ((1, 1), (1, 1), (0, 0)))
        windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(0, 1))
        y = windows.reshape(1024, -1) @ w["head.weight"].reshape(64, -1).T + w["head.bias"]
        y = _gelu(y) @ w["net.1.decode.6.weight"].reshape(64) + w["net.1.decode.6.bias"]
        logits = y.reshape(32, 32)
        if with_tokens:
            return logits, features[1].reshape(32, 32, 384)
        return logits

    def predict(self, rgb):
        return (self._view(rgb) + self._view(rgb[:, ::-1])[:, ::-1]) * 0.5

    def predict_context(self, rgb):

        a, tokens = self._view(rgb, with_tokens=True)
        b, flipped = self._view(rgb[:, ::-1], with_tokens=True)
        raw = (a + b[:, ::-1]) * 0.5
        context = context_map((tokens + flipped[:, ::-1]) * 0.5)
        return raw, contextualize(raw, context)

    def locate(self, image, app_boxes=None):
        raw, adjusted = self.predict_context(rgb_input(image))

        def infer(crop):
            return peaks(self.predict(rgb_input(crop)))

        return proposals(image, raw, adjusted, infer, app_boxes)
