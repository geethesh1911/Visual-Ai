"""Check coverage and report paired results, including optional injected clutter."""
import argparse
from pathlib import Path

from measure_metal import checked, compare, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    items = read(args.manifest)
    ids = {it['id'] for it in items}
    if len(ids) != len(items):
        parser.error('Duplicate image IDs')
    methods = {k:checked(args.folder/(k+'.jsonl'), ids)
               for k in ('raw','focused','seed','result')}
    splits = {'all':items}
    if all('roi' in it for it in items):
        splits = {key:[it for it in items if it['id'].startswith(key+'/')] for key in ('plain','clutter')}
    for name, subset in splits.items():
        print(name, 'mIoU, accuracy at 0.5, instance recall at 0.5, boxes on clean')
        compare(subset, methods, [('focused','result'),('raw','result')], False)
        if name != 'all':
            for key, predictions in methods.items():
                outside = missing = 0
                for it in subset:
                    boxes = predictions[it['id']]
                    if not boxes:
                        missing += 1
                        continue
                    x,y,u,v = boxes[0]
                    l,t,r,b = it['roi']
                    outside += int(not (l <= (x+u)/2 <= r and t <= (y+v)/2 <= b))
                print(key, 'outside original', outside, 'missing', missing, 'total', len(subset))


if __name__ == '__main__':
    main()
