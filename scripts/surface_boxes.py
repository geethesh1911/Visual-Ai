"""Localize surface patterns. No defect decision is made here."""
import cv2
import numpy as np


def relative(m):
    m = cv2.resize(m.astype('f'), (256, 256))
    bg = np.median(m)
    return (m-bg) / max(float(m.max()-bg), 1e-5)


def peaks(logits, reference_map=None):
    m = relative(logits)
    threshold = .30
    if reference_map is not None:
        m = .35*m + .65*relative(reference_map)
        threshold = .4
    if m.max() < .01:
        return []
    b = np.uint8(m >= threshold*m.max())
    n, labels, stats, _ = cv2.connectedComponentsWithStats(b)
    candidates = []
    for j in range(1, n):
        x,y,w,h,_ = stats[j].tolist()
        sl = np.s_[y:y+h, x:x+w]
        value = float(m[sl][labels[sl]==j].max())
        candidates.append((value, [x/256, y/256, (x+w)/256, (y+h)/256]))
    return sorted(candidates, reverse=True)


def refine(box, logits):
    """Suggest a tighter box only where one dominant response supports it."""
    return decide(box, peaks(logits))[0]


def decide(box, candidates):
    """Return the final box and the first rule that prevented replacement."""
    x,y,u,v = box
    area = (u-x)*(v-y)
    if area <= 0 or area > .5:
        return box, 'source_size'
    if not candidates:
        return box, 'no_peak'
    eligible = []
    inside = False
    for strength, candidate in candidates:
        a,b,c,d = candidate
        cx,cy = (a+c)/2,(b+d)/2
        if not (x <= cx <= u and y <= cy <= v) or strength < .68:
            continue
        inside = True
        mass = (c-a)*(d-b)
        overlap = max(0, min(c,u)-max(a,x))*max(0, min(d,v)-max(b,y))
        if overlap >= .85*mass:
            eligible.append((strength, candidate, mass/area))
    if not inside:
        return box, 'outside'
    if not eligible:
        return box, 'overlap'
    if len(eligible) > 1:
        return box, 'multiple'
    _, candidate, fraction = eligible[0]
    if .05 <= fraction <= .62:
        return candidate, 'suggestion'
    return box, 'too_small' if fraction < .05 else 'too_large'
