"""Export the generic single-photo network, including the mirrored view."""
from pathlib import Path
import argparse
import numpy as np
import torch
from torch import nn
import onnxruntime as ort
from safetensors.torch import load_file
from forge import Encoder, Head


class Surface(nn.Module):
    def __init__(self, weights):
        super().__init__()
        head = Head()
        head.load_state_dict(load_file(weights))
        self.net = nn.Sequential(Encoder(), head)

    def forward(self, rgb):
        x = self.net(torch.stack([rgb, rgb.flip(1)]))[:,0]
        return .5*(x[0] + x[1].flip(1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)
    model = Surface(args.weights).eval()
    x = torch.randint(256, (448,448,3), dtype=torch.uint8)
    with torch.no_grad():
        torch.onnx.export(model, (x,), args.out, input_names=['rgb'], output_names=['logits'],
                          opset_version=18, dynamo=False)
        ort_session = ort.InferenceSession(args.out, providers=['CPUExecutionProvider'])
        for img in [x, torch.randint_like(x, 256)]:
            y = ort_session.run(None, {'rgb':img.numpy()})[0]
            print('max absolute error', np.abs(y-model(img).numpy()).max())
            np.testing.assert_allclose(y, model(img).numpy(), atol=.002)
