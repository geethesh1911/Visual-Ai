"""Train a patch classifier on generated surfaces. No target images needed."""

import argparse
import random as rng
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn
from transformers import AutoModel

SIDE = 392


def surface(s):
    def point():
        return (rng.randrange(s), rng.randrange(s))

    def color():
        c = rng.randint(25, 230)
        return tuple(c + rng.randrange(-25, 25) for _ in range(3))

    base = np.full((s, s, 3), rng.randint(15, 235), np.uint8)
    base[:] = color()
    for _ in range(rng.randint(2, 10)):
        p = point()
        r = rng.randint(15, s // 2)
        col = color()
        edge = rng.choice([1, 2, 3, 6, -1, -1, -1])
        if rng.random() < 0.5:
            cv2.circle(base, p, r, col, edge, cv2.LINE_AA)
        else:
            cv2.rectangle(base, p, point(), col, edge, cv2.LINE_AA)
    if rng.random() < 0.6:
        p = point()
        step = rng.randint(12, 55)
        col = color()
        for y in range(p[1] % step, s, step):
            cv2.line(base, (0, y), (s, y), col, rng.choice([1, 2]))
    rot = cv2.getRotationMatrix2D(point(), rng.uniform(0, 360), 1)
    base = cv2.warpAffine(base, rot, (s, s), borderMode=cv2.BORDER_REFLECT)
    z = rng.randint(2, 6)
    shading = cv2.resize(np.random.randn(z, z).astype("f"), (s, s), interpolation=cv2.INTER_CUBIC)
    noise = np.random.randn(s, s).astype("f") * rng.uniform(1, 25)
    if rng.random() < 0.5:
        noise = cv2.blur(noise, (7, 1)) * 2
    return np.clip(base + (noise + shading * 28)[:, :, None], 0, 255).astype("uint8")


def damage(base):
    s = len(base)
    y = np.zeros((s, s), np.uint8)
    im = base.copy()
    for _ in range(rng.choice([0, 1, 1, 1, 2, 3])):
        m = np.zeros_like(y)
        x0, y0 = rng.randrange(s), rng.randrange(s)
        t = rng.uniform(-np.pi, np.pi)
        a, b = np.cos(t), np.sin(t)
        length = rng.randint(12, 170)
        if rng.random() < 0.56:
            width = rng.choice([1, 1, 2, 3, 5])
            jitter = rng.uniform(0, 2)
            pts = [
                (x0 + a * d + rng.gauss(0, jitter), y0 + b * d + rng.gauss(0, jitter))
                for d in range(-length // 2, length // 2, 4)
            ]
            cv2.polylines(m, [np.int32(pts)], False, 255, width, cv2.LINE_AA)
        else:
            r = rng.randint(3, 29)
            ratio = rng.uniform(0.25, 1)
            pts = []
            for phi in np.arange(0, 6.28, 0.25):
                u, v = (
                    r * np.cos(phi) * rng.uniform(0.5, 1.25),
                    r * ratio * np.sin(phi) * rng.uniform(0.5, 1.25),
                )
                pts.append((x0 + a * u - b * v, y0 + b * u + a * v))
            cv2.fillPoly(m, [np.int32(pts)], 255, cv2.LINE_AA)
        roi = cv2.boundingRect(m)
        x, z, w, h = roi
        sl = np.s_[z : z + h, x : x + w]
        mask = m[sl].astype("f") / 255
        shade = rng.choice([0, 15, 240, 255, rng.randrange(256)])
        fill = shade + np.random.randn(h, w, 1).astype("f") * rng.uniform(0, 60)
        if rng.random() < 0.3:
            fill = fill * np.array([1, 0.69, 0.4])
        im[sl] = np.clip(im[sl] + (fill - im[sl]) * mask[..., None] * rng.uniform(0.45, 1), 0, 255)
        y = cv2.max(y, m)
    if rng.random() < 0.6:
        im = cv2.GaussianBlur(im, (5, 5), rng.uniform(0.4, 1.6))
    return im, y


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = AutoModel.from_pretrained("facebook/dinov2-small").eval()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]))

    def forward(self, x):
        n, h, w, _ = x.shape
        x = ((x.float() / 255 - self.mean) / self.std).permute(0, 3, 1, 2)
        hs = self.model(pixel_values=x, output_hidden_states=True).hidden_states
        feats = torch.cat([F.normalize(hs[i][:, 1:], dim=-1) for i in (6, 9, 12)], -1)
        return feats.reshape(n, h // 14, w // 14, -1).permute(0, 3, 1, 2) * 20


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(384 * 3, 96, 1)
        self.decode = nn.Sequential(
            nn.BatchNorm2d(192),
            nn.GELU(),
            nn.Dropout2d(0.15),
            nn.Conv2d(192, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 1, 1),
        )

    def forward(self, x):
        x = self.conv(x)
        return self.decode(torch.cat([x, x - x.mean((2, 3), keepdim=True)], 1))


def train():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=500)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    rng.seed(101)
    np.random.seed(101)
    torch.manual_seed(101)
    cv2.setNumThreads(1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = Encoder().to(dev).eval()
    head = Head().to(dev).train()
    opt = torch.optim.AdamW(head.parameters(), lr=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=0.0001)
    for k in range(1, args.steps + 1):
        x, y = zip(*(damage(surface(SIDE)) for _ in range(8)))
        with torch.no_grad(), torch.autocast(dev, enabled=dev == "cuda"):
            feats = model(torch.from_numpy(np.stack(x)).to(dev))
        target = torch.from_numpy(np.stack(y)).to(dev).float()[:, None] / 255
        target = F.max_pool2d(target, 14).clamp(0, 1)
        logits = head(feats.float())
        p = logits.sigmoid()
        loss = F.binary_cross_entropy_with_logits(logits, target, pos_weight=logits.new_tensor(5.0))
        loss = loss + 1 - (2 * (p * target).sum() + 1) / (p.sum() + target.sum() + 1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if k % 50 == 0 or k == args.steps:
            print(k, loss.item(), flush=True)
            save_file(head.state_dict(), str(out / f"head{k}.safetensors"))


if __name__ == "__main__":
    train()
