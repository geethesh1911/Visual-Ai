"""Run the surface-box proposal model locally on triaged photos. No network access."""
import argparse
import csv
from collections import defaultdict, Counter
from datetime import datetime
import json
import os
from pathlib import Path
import random

if __name__ == '__main__':
    # Keep the small batched attention products from oversubscribing the CPU.
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')

import cv2
import numpy as np

from common import read_image, write_image
from surface_boxes import decide, peaks
from local_focus import focus

HERE = Path(__file__).resolve().parent
COORDS = ['x0','y0','x1','y1']


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def save(path, records):
    if records:
        with path.open('w',encoding='utf-8-sig',newline='') as f:
            w = csv.DictWriter(f,fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)


def session(model, backend='auto'):
    if backend != 'numpy':
        try:
            import onnxruntime as ort
        except (ImportError, OSError) as exc:
            if backend == 'onnx':
                raise
            print(f'ONNX Runtime unavailable ({exc}). Using the NumPy CPU fallback.', flush=True)
            backend = 'numpy'
    if backend == 'numpy':
        from surface_numpy import SurfaceNumpy
        return SurfaceNumpy(model)
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 4
    return ort.InferenceSession(str(model), settings, providers=['CPUExecutionProvider'])


def logits(engine, im):
    x = cv2.resize(im,(448,448),interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
    if hasattr(engine, 'predict'):
        return engine.predict(rgb)
    return engine.run(None, {'rgb': rgb})[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--triage', type=Path, default=Path('work/triage.csv'))
    ap.add_argument('--pred', type=Path, default=Path('work/predictions.csv'))
    ap.add_argument('--model', type=Path, default=HERE/'surface.onnx')
    ap.add_argument('--backend', choices=['auto','onnx','numpy'], default='auto',
                    help='Use ONNX Runtime when available, otherwise NumPy with the bundled model.')
    ap.add_argument('--out', type=Path, default=Path('work/surface'))
    ap.add_argument('--compare', action='store_true',
                    help='Open the local comparison of all eligible boxes in your browser.')
    ap.add_argument('--focus', action='store_true',
                    help='Compare a second pass around the model and app boxes. Opens the comparison locally.')
    args = ap.parse_args()
    for path in (args.triage, args.pred, args.model):
        if not path.is_file():
            ap.error(f'Missing {path}. Run from the project root and check input paths.')
    triage, predictions = rows(args.triage), rows(args.pred)
    if not triage or not predictions:
        ap.error('Empty triage or prediction file')
    if not {'path','decision'} <= triage[0].keys() or not {'row_id','image_name','box_info'} <= predictions[0].keys():
        ap.error('Expected the triage.py and extract_predictions.py CSV formats.')
    lookup = defaultdict(dict)
    for row in triage:
        p = Path(row['path'])
        lookup[p.name.strip().casefold()][p] = row['decision']
    groups = defaultdict(list)
    for row in predictions:
        groups[row['image_name'].strip().casefold()].append(row)
    engine = session(args.model, args.backend)
    print(f'Loaded {type(engine).__name__}. Checking {len(groups)} image names.', flush=True)
    dest = args.out/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    dest.mkdir(parents=True)
    review, key, audit, comparisons, diagnostics = [], [], [], [], []
    experiments = []
    def infer(image):
        return peaks(logits(engine, image))
    rand = random.SystemRandom()
    for number, (name, group) in enumerate(groups.items(), 1):
        paths = lookup[name]
        status = None
        if not paths:
            status = 'outside_triage'
        elif len(paths)>1:
            status = 'ambiguous_name'
        elif next(iter(paths.values())) != 'keep':
            status = 'excluded_by_triage'
        im = None
        for row in group:
            reason = status
            decision = ''
            if not reason and row['box_info'] != 'boxes':
                reason = 'no_source_box'
            if not reason:
                try:
                    box = [float(row[c]) for c in COORDS]
                    x,y,u,v = box
                    if not (0<=x<u<=1 and 0<=y<v<=1):
                        reason = 'invalid'
                except (KeyError, ValueError, TypeError):
                    reason = 'invalid'
            if not reason and im is None:
                try:
                    im = read_image(next(iter(paths)))
                except (OSError, cv2.error):
                    im = None
                if im is None:
                    reason = 'unreadable'
                else:
                    candidates = infer(im)
                    cache = {(0, 0, im.shape[1], im.shape[0]): candidates}
                    filename = f'photos/p{rand.getrandbits(60):015x}.jpg'
                    h,w = im.shape[:2]
                    scale = min(1,1800/max(h,w))
                    thumb = cv2.resize(im, (max(1,round(w*scale)),max(1,round(h*scale))), interpolation=cv2.INTER_AREA)
                    write_image(dest/filename,thumb)
            if not reason:
                new, decision = decide(box, candidates)
                strongest = candidates[0][1] if candidates else None
                comparisons.append(dict(img=filename, original=box, candidate=strongest,
                                        final=new, decision=decision))
                if args.focus:
                    independent = focus(im, strongest, infer, cache)
                    guided = focus(im, box, infer, cache)
                    comparisons[-1].update(independent=independent, guided=guided)
                    for mode, seed, result in [('independent',strongest,independent), ('guided',box,guided)]:
                        experiments.append(dict(case=len(comparisons), mode=mode, changed=result!=seed,
                                                **dict(zip(COORDS, result or [None]*4))))
                diagnostics.append(dict(case=len(comparisons), row_id=row['row_id'],
                                        box_idx=row.get('box_idx'), decision=decision,
                                        **dict(zip(COORDS, strongest or [None]*4))))
                reason = 'unchanged'
                if new != box:
                    reason = 'suggestion'
                    for c,value in zip(COORDS,new):
                        row[c] = value
                    idx = f'r{rand.getrandbits(60):015x}'
                    side = rand.choice(['A','B'])
                    review.append(dict(id=idx,img=filename,boxes=[new,box] if side=='A' else [box,new]))
                    key.append(dict(id=idx,row_id=row['row_id'],box_idx=row.get('box_idx'),proposal=side))
            audit.append(dict(row_id=row['row_id'],box_idx=row.get('box_idx'),status=reason,decision=decision))
        if number == 1 or number % 10 == 0 or number == len(groups):
            print(f'Checked {number}/{len(groups)} image names, {len(review)} suggestions.', flush=True)
    rand.shuffle(review)
    save(dest/'predictions.csv',predictions)
    save(dest/'audit.csv',audit)
    save(dest/'candidates.csv', diagnostics)
    save(dest/'focus.csv', experiments)
    save(dest/'key.csv',key)
    template = (HERE/'review.html').read_text(encoding='utf-8')
    (dest/'review.html').write_text(template.replace('/*DATA*/[]',json.dumps(review)),encoding='utf-8')
    page = dest/'compare.html'
    template = (HERE/'compare.html').read_text(encoding='utf-8')
    page.write_text(template.replace('/*DATA*/[]',json.dumps(comparisons)), encoding='utf-8')
    counts = Counter(r['status'] for r in audit)
    print('Prediction rows by status',dict(counts))
    if review:
        print('Blind review of suggested changes', (dest/'review.html').resolve())
    if not counts['unchanged'] and not counts['suggestion']:
        raise SystemExit('No box could be evaluated. Check audit.csv and run from the project root.')
    print('Box decisions', dict(Counter(r['decision'] for r in diagnostics)))
    print('Compare all eligible boxes', page.resolve())
    if args.compare or args.focus:
        import webbrowser
        webbrowser.open(page.resolve().as_uri())


if __name__=='__main__':
    main()
