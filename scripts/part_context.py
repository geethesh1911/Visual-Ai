"""Soft foreground preference from one photo's DINOv2 block 9 tokens."""
import numpy as np
from local_focus import focus
from surface_boxes import peaks


def context_map(tokens):
    """Estimate how much each patch looks like the interior vs the border.

    The inner 22x22 patches and outer two rings are seeds, not a hard crop.
    Any patch, including an edge patch, can receive full weight.
    """
    grid = np.asarray(tokens, dtype=np.float32).reshape(32, 32, 384)
    edge = np.ones((32, 32), bool)
    edge[2:-2, 2:-2] = False
    background = grid[edge].mean(axis=0)
    direction = grid[5:-5, 5:-5].mean(axis=(0, 1)) - background
    contrast = float(direction @ direction)
    if contrast < 1e-6:
        return np.ones((32, 32), np.float32)
    return np.clip(((grid - background) @ direction) / contrast, 0, 1)


def contextualize(logits, context):
    """Attenuate likely background while retaining a fifth of its signal."""
    return (logits - np.median(logits)) * (.2 + .8 * context)


def proposals(image, raw, adjusted, infer):
    """Return the old full-image location, adjusted seed and optional zoom.

    A strong response justifies spending compute on a closer view. The
    threshold is specific to this network and does not decide pass/fail.
    """
    before, after = peaks(raw), peaks(adjusted)
    old = before[0][1] if before else None
    seed = after[0][1] if after else old
    zoom = bool(seed and adjusted.max() + np.median(raw) >= 5)
    cache = {(0, 0, image.shape[1], image.shape[0]): before}
    result = focus(image, seed, infer, cache) if zoom else seed
    return dict(raw=old, seed=seed, result=result, zoom=zoom)
