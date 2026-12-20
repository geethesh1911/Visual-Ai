"""Cache dense logits for development and benchmark evaluation."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file
from forge import Encoder, Head


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--side', default=448, type=int)
    ap.add_argument('--flip', action='store_true')
    args = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    head = Head()
    head.load_state_dict(load_file(args.weights))
    model = torch.nn.Sequential(Encoder(), head).to(dev).eval()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = [json.loads(line) for line in Path(args.manifest).read_text().splitlines()]
    for i, it in enumerate(items):
        im = cv2.imread(it['image'])
        h, w = im.shape[:2]
        s = args.side
        size = tuple(round(a * s / min(w,h) / 14)*14 for a in (w, h))
        rgb = cv2.resize(im, size, interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()
        x = torch.from_numpy(rgb).to(dev)
        views = [x, x.flip(1)] if args.flip else [x]
        m = model(torch.stack(views))[:, 0]
        result = (m[0] + m[1].flip(1))/2 if args.flip else m[0]
        np.save(out / (it['id'].replace('/', '__')+'.npy'), result.cpu().numpy())
        if (i+1)%50 == 0:
            print(i+1, flush=True)


if __name__ == '__main__':
    main()
