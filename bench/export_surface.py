"""Export the generic single-photo network, including the mirrored view."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from train import Encoder, Head
from safetensors.torch import load_file
from torch import nn


def build(model):
    data = model.read_bytes()
    graph = onnx.load_model_from_string(data).graph
    names = {}
    for n in graph.node:
        if n.op_type == "MatMul" and n.input[1].startswith("onnx::"):
            names[n.input[1]] = (
                n.name.split("/encoder/")[1].replace("/MatMul", ".weight").replace("/", ".")
            )
        if n.op_type == "Conv" and n.input[1].startswith("onnx::"):
            names[n.input[1]] = "head.weight"
            names[n.input[2]] = "head.bias"
    entries = {}
    start = 0
    for t in graph.initializer:
        if t.data_type != onnx.TensorProto.FLOAT or not t.raw_data:
            raise ValueError(t.name)
        serialized = t.SerializeToString()
        pos = data.index(serialized, start)
        start = pos + len(serialized)
        offset = pos + serialized.index(t.raw_data)
        key = names.get(t.name, t.name).removeprefix("net.0.model.encoder.")
        if key.startswith("onnx::Concat_"):
            key = "cls_position"
        if key.startswith("onnx::Reshape_"):
            key = "grid_position"
        if key in entries:
            raise ValueError(key)
        entries[key] = [offset, list(t.dims)]
    model.with_suffix(".index.json").write_text(
        json.dumps(
            {"sha256": hashlib.sha256(data).hexdigest(), "weights": entries}, indent=None
        ).replace('], "', '],\n"')
        + "\n",
        encoding="utf8",
    )


class Surface(nn.Module):
    def __init__(self, weights):
        super().__init__()
        head = Head()
        head.load_state_dict(load_file(weights))
        self.net = nn.Sequential(Encoder(), head)

    def forward(self, rgb):
        x = self.net(torch.stack([rgb, rgb.flip(1)]))[:, 0]
        return 0.5 * (x[0] + x[1].flip(1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)
    model = Surface(args.weights).eval()
    x = torch.randint(256, (448, 448, 3), dtype=torch.uint8)
    with torch.no_grad():
        torch.onnx.export(
            model,
            (x,),
            args.out,
            input_names=["rgb"],
            output_names=["logits"],
            opset_version=18,
            dynamo=False,
        )
        ort_session = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
        for img in [x, torch.randint_like(x, 256)]:
            y = ort_session.run(None, {"rgb": img.numpy()})[0]
            print("max absolute error", np.abs(y - model(img).numpy()).max())
            np.testing.assert_allclose(y, model(img).numpy(), atol=0.002)

    build(Path(args.out))
