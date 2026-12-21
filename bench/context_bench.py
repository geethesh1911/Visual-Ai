"""Run paired single-photo localization variants on the same benchmark images."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from safetensors.torch import load_file
import torch

from forge import Encoder, Head
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from local_focus import focus
from part_context import context_map, contextualize, proposals
from surface_boxes import peaks


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    enc = Encoder().eval().to(device)
    head = Head()
    head.load_state_dict(load_file(args.weights))
    head = head.eval().to(device)

    def forward(im):
        rgb = cv2.resize(im, (448,448), interpolation=cv2.INTER_AREA)[:,:,::-1]
        x = torch.from_numpy(np.stack([rgb, rgb[:,::-1]])).to(device)
        features = enc(x)
        m = head(features)[:,0]
        tokens = features[:,384:768]
        grid = ((tokens[0]+tokens[1].flip(-1))/40).permute(1,2,0)
        return ((m[0]+m[1].flip(-1))*.5).cpu().numpy(), grid.cpu().numpy()

    def infer(im):
        return peaks(forward(im)[0])

    items = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    outputs = {k:[] for k in ('raw','focused','seed','result')}
    for i, it in enumerate(items,1):
        image = cv2.imread(it['image'])
        if image is None:
            raise ValueError(it['id'])
        m, grid = forward(image)
        result = proposals(image, m, contextualize(m, context_map(grid)), infer)
        cache = {(0,0,image.shape[1],image.shape[0]):peaks(m)}
        result['focused'] = focus(image, result['raw'], infer, cache)
        for k, lines in outputs.items():
            b = result[k]
            lines.append(json.dumps(dict(id=it['id'], boxes=[b] if b else [])))
        if i%25 == 0:
            print(i, len(items), flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    for k,lines in outputs.items():
        (args.out/(k+'.jsonl')).write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
