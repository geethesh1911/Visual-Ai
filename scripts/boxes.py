"""Localize surface patterns. No defect decision is made here."""

import cv2
import numpy as np


def relative(m):
    m = cv2.resize(m.astype("f"), (256, 256))
    bg = np.median(m)
    return (m - bg) / max(float(m.max() - bg), 1e-5)


def peaks(logits, reference_map=None):
    m = relative(logits)
    threshold = 0.30
    if reference_map is not None:
        m = 0.35 * m + 0.65 * relative(reference_map)
        threshold = 0.4
    if m.max() < 0.01:
        return []
    b = np.uint8(m >= threshold * m.max())
    n, labels, stats, _ = cv2.connectedComponentsWithStats(b)
    candidates = []
    for j in range(1, n):
        x, y, w, h, _ = stats[j].tolist()
        sl = np.s_[y : y + h, x : x + w]
        value = float(m[sl][labels[sl] == j].max())
        candidates.append((value, [x / 256, y / 256, (x + w) / 256, (y + h) / 256]))
    return sorted(candidates, reverse=True)


def decide(box, candidates):
    """Return the final box and the first rule that prevented replacement."""
    x, y, u, v = box
    area = (u - x) * (v - y)
    if area <= 0 or area > 0.5:
        return box, "source_size"
    if not candidates:
        return box, "no_peak"
    eligible = []
    inside = False
    for strength, candidate in candidates:
        a, b, c, d = candidate
        cx, cy = (a + c) / 2, (b + d) / 2
        if not (x <= cx <= u and y <= cy <= v) or strength < 0.68:
            continue
        inside = True
        mass = (c - a) * (d - b)
        overlap = max(0, min(c, u) - max(a, x)) * max(0, min(d, v) - max(b, y))
        if overlap >= 0.85 * mass:
            eligible.append((strength, candidate, mass / area))
    if not inside:
        return box, "outside"
    if not eligible:
        return box, "overlap"
    if len(eligible) > 1:
        return box, "multiple"
    _, candidate, fraction = eligible[0]
    if 0.05 <= fraction <= 0.62:
        return candidate, "suggestion"
    return box, "too_small" if fraction < 0.05 else "too_large"


def window(shape, box, factor=2.5):
    h, w = shape[:2]
    x, y, u, v = box
    side = max(112, round(factor * max((u - x) * w, (v - y) * h)))

    def span(center, length):
        size = min(length, side)
        start = max(0, min(round(center * length - size / 2), length - size))
        return start, start + size

    left, right = span((x + u) / 2, w)
    top, bottom = span((y + v) / 2, h)
    return left, top, right, bottom


def project(shape, crop, candidates):
    h, w = shape[:2]
    l, t, r, b = crop
    return [
        (s, [(l + x * (r - l)) / w, (t + y * (b - t)) / h, (l + u * (r - l)) / w, (t + v * (b - t)) / h])
        for s, (x, y, u, v) in candidates
    ]


def select(seed, candidates):
    """Rank nearby components by relative response with a center distance penalty.

    The candidate may cross the seed boundary, shift, grow or shrink.
    """
    x, y, u, v = seed
    best = -1
    selected = None
    for strength, candidate in candidates:
        a, b, g, h = candidate
        dx = abs(a + g - x - u) / (2 * (u - x))
        dy = abs(b + h - y - v) / (2 * (v - y))
        area_ratio = (g - a) * (h - b) / ((u - x) * (v - y))
        if max(dx, dy) > 0.8 or not 0.02 <= area_ratio <= 3:
            continue
        score = strength - 0.45 * (dx**2 + dy**2)
        if score > best:
            best, selected = score, candidate
    return selected if best >= 0.62 else seed


def focus(image, seed, infer, cache):
    """Cache per photo so identical crops share a forward pass."""
    if seed is None:
        return None
    rect = window(image.shape, seed)
    if rect not in cache:
        l, t, r, b = rect
        cache[rect] = project(image.shape, rect, infer(image[t:b, l:r]))
    return select(seed, cache[rect])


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
    return (logits - np.median(logits)) * (0.2 + 0.8 * context)


def proposals(image, raw, adjusted, infer, app_boxes=None):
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
    output = dict(raw=old, seed=seed, result=result, zoom=zoom)
    if app_boxes is not None:
        # These comparison views never affect the independent proposal.
        output["focused"] = focus(image, old, infer, cache)
        output["guided"] = [focus(image, box, infer, cache) for box in app_boxes]
        output["tightened"] = [decide(box, before)[0] for box in app_boxes]
    return output
