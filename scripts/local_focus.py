"""Box-centered view for a second localization pass on an original photo."""


def window(shape, box, factor=2.5):
    h, w = shape[:2]
    x, y, u, v = box
    side = max(112, round(factor * max((u-x)*w, (v-y)*h)))
    def span(center, length):
        size = min(length, side)
        start = max(0, min(round(center*length-size/2), length-size))
        return start, start+size
    left, right = span((x+u)/2, w)
    top, bottom = span((y+v)/2, h)
    return left, top, right, bottom


def project(shape, crop, candidates):
    h, w = shape[:2]
    l,t,r,b = crop
    return [(s, [(l+x*(r-l))/w, (t+y*(b-t))/h, (l+u*(r-l))/w, (t+v*(b-t))/h])
            for s, (x,y,u,v) in candidates]


def select(seed, candidates):
    """Rank nearby components by relative response with a center distance penalty.

    The candidate may cross the seed boundary, shift, grow or shrink.
    """
    x, y, u, v = seed
    best = -1
    selected = None
    for strength, candidate in candidates:
        a, b, g, h = candidate
        dx = abs(a+g-x-u) / (2*(u-x))
        dy = abs(b+h-y-v) / (2*(v-y))
        area_ratio = (g-a)*(h-b) / ((u-x)*(v-y))
        if max(dx, dy) > .8 or not .02 <= area_ratio <= 3:
            continue
        score = strength - .45*(dx**2 + dy**2)
        if score > best:
            best, selected = score, candidate
    return selected if best >= .62 else seed


def focus(image, seed, infer, cache):
    """Cache per photo so identical crops share a forward pass."""
    if seed is None:
        return None
    rect = window(image.shape, seed)
    if rect not in cache:
        l, t, r, b = rect
        cache[rect] = project(image.shape, rect, infer(image[t:b, l:r]))
    return select(seed, cache[rect])
