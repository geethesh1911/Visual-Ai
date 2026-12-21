"""Paired synthetic edge clutter for development only. Original pixels stay intact."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def pair(image, boxes, side, rng):
    h,w = image.shape[:2]
    pad = min(h,w)//4
    left, right, top, bottom = [pad if i == side else 0 for i in range(4)]
    base = np.full((h+top+bottom,w+left+right,3), 115, 'uint8')
    base[top:top+h,left:left+w] = image
    stress = base.copy()
    band = np.full((pad, w if side >= 2 else h, 3), 115, 'uint8')
    length = band.shape[1]
    for _ in range(9):
        x,y = rng.integers(0,length),rng.integers(0,pad)
        cv2.line(band, (x,y), (x+int(rng.integers(-100,100)),y+80),
                 (220,220,220), int(rng.integers(1,5)), cv2.LINE_AA)
    cv2.line(band,(0,pad//3),(length,pad//2),(20,200,245),pad//5)
    size = pad//2
    x = int(rng.integers(0,length-size))
    y = pad//4
    tag = rng.integers(0,2,(17,17),dtype='uint8')*255
    band[y:y+size,x:x+size] = cv2.resize(tag,(size,size),interpolation=cv2.INTER_NEAREST)[:,:,None]
    if side < 2:
        start = 0 if left else w
        stress[:,start:start+pad] = band.transpose(1,0,2)
    elif top:
        stress[:pad] = band
    else:
        stress[h:] = band
    assert np.array_equal(stress[top:top+h,left:left+w],image)
    def convert(b):
        x,y,u,v = b
        return [(left+x*w)/base.shape[1],(top+y*h)/base.shape[0],
                (left+u*w)/base.shape[1],(top+v*h)/base.shape[0]]
    return base, stress, [convert(b) for b in boxes], convert([0,0,1,1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    items = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    rng = np.random.default_rng(92)
    with (args.out/'paired.jsonl').open('w',encoding='utf8') as f:
        for i,it in enumerate(it for it in items if it['label']=='anomaly'):
            im = cv2.imread(it['image'])
            clean, stress, boxes, roi = pair(im, it['gt_boxes'], i%4, rng)
            for key,view in [('plain',clean),('clutter',stress)]:
                dest = args.out/f'{key}-{i}.png'
                if not cv2.imwrite(str(dest),view):
                    raise IOError(dest)
                row = dict(it,id=key+'/'+it['id'],gt_boxes=boxes,image=str(dest),roi=roi,
                           height=view.shape[0],width=view.shape[1],mask=None)
                f.write(json.dumps(row)+'\n')


if __name__ == '__main__':
    main()
