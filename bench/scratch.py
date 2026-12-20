"""Few-shot scratch segmentation on textured sheet metal using simulated damage."""
import argparse
import json
import math
from pathlib import Path
import random as r

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file, load_file


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU())


class Scratch(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.ModuleList([block(1, 8), block(8, 16), block(16, 32), block(32, 64)])
        self.bridge = block(64, 96)
        self.dec = nn.ModuleList([block(160, 48), block(80, 32), block(48, 16), block(24, 8)])
        self.out = nn.Conv2d(8, 1, 1)

    def forward(self, x):
        skips = []
        for mod in self.enc:
            x = mod(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bridge(x)
        for mod in self.dec:
            x = mod(torch.cat([F.interpolate(x, scale_factor=2), skips.pop()], 1))
        return self.out(x)


def sample(refs, s=256):
    src = r.choice(refs)
    n = int(r.uniform(1.25, 3.25) * s)
    x, y = r.randrange(src.shape[1]-n), r.randrange(src.shape[0]-n)
    a = src[y:y+n, x:x+n]
    a = cv2.resize(a, (s, s), interpolation=cv2.INTER_AREA).astype('f')/255
    a = np.rot90(a, r.randrange(4)).copy()
    a = np.clip(a**r.uniform(.65, 1.5)*r.uniform(.6, 1.5), 0, 1)
    masks = np.zeros_like(a)
    for _ in range(r.choice([0, 1, 1, 1, 2, 2, 3])):
        mask = np.zeros((s, s), np.uint8)
        cx, cy, theta = r.randrange(s), r.randrange(s), r.uniform(0, math.pi)
        t = r.randint(25, 210)
        v = np.arange(-t, t+1, 4)
        j = r.uniform(-5, 5) * (v/t)**2
        pts = np.stack([cx+v*np.cos(theta)-j*np.sin(theta), cy+v*np.sin(theta)+j*np.cos(theta)], 1)
        cv2.polylines(mask, [np.int32(pts*16)], False, 255, r.choice([1, 1, 1, 2, 3, 4]), cv2.LINE_AA, 4)
        m = mask.astype('f')/255
        masks = np.maximum(masks, m)
        add = cv2.GaussianBlur(m, (5, 5), r.uniform(.25, 1.05))
        a = np.clip(a + add * np.random.uniform(.5, 1.3, a.shape).astype('f') * r.uniform(.4, 1.4), 0, 1)
    return a, masks


def train(refs, dev, model, steps, out):
    refs = [cv2.imread(p, 0) for p in refs]
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0002)
    for k in range(1, steps+1):
        x, y = zip(*(sample(refs) for _ in range(8)))
        x, y = [torch.from_numpy(np.stack(a)).to(dev)[:, None] for a in (x,y)]
        logits = model(x)
        p = logits.sigmoid()
        loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=logits.new_tensor(4.))
        loss = loss + 1 - (2*(p*y).sum()+1)/(p.sum()+y.sum()+1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if k%100 == 0 or k==steps:
            print(k, loss.item(), flush=True)
            save_file(model.state_dict(), str(out/f'scratch{k}.safetensors'))


@torch.no_grad()
def infer(im, model, dev):
    h,w = im.shape
    shape = (w//32*16, h//32*16)
    x = cv2.resize(im, shape, interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(x).to(dev).float()/255
    return model(x[None, None])[0,0].sigmoid().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, default=800)
    ap.add_argument('--weights')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    r.seed(42)
    torch.manual_seed(42)
    np.random.seed(42)
    cv2.setNumThreads(1)
    torch.backends.cudnn.allow_tf32 = True
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    items = [json.loads(line) for line in Path(args.manifest).read_text().splitlines()]
    model = Scratch().to(dev)
    if args.weights:
        model.load_state_dict(load_file(args.weights))
    else:
        train(items[0]['refs'], dev, model, args.steps, out)
    model.eval()
    for it in items:
        p = infer(cv2.imread(it['image'], 0), model, dev)
        np.save(out / (it['id'].replace('/', '__')+'.npy'), (255*p).astype('uint8'))


if __name__ == '__main__':
    main()
