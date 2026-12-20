"""Require complete prediction coverage. Compare paired scores on independent units."""
from pathlib import Path
import argparse
import json
import sys
import cv2
import numpy as np
import score
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from surface_boxes import peaks, refine


def scratches(m):
    # Join nearby fragments. Measure original support, then pad 2 px.
    b = np.uint8(m >= 50)
    h,w = m.shape
    n,labels,stats,_ = cv2.connectedComponentsWithStats(cv2.dilate(b,np.ones((11,11),np.uint8)))
    boxes = []
    for x,y,ww,hh,_ in stats[1:]:
        if max(ww,hh)-10 <= 65:
            continue
        boxes.append([max(0,x+3)/w, max(0,y+3)/h, min(w,x+ww-3)/w, min(h,y+hh-3)/h])
    return boxes


def read(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]


def checked(path, ids):
    rows = read(path)
    assert len(rows)==len(ids) and {r['id'] for r in rows}==ids, path
    assert all(not r.get('error') and score.clean(r['boxes'])==r['boxes'] for r in rows), path
    return {r['id']:r['boxes'] for r in rows}


def compare(items, methods, pairs, sheet):
    curves = {}
    clean = [i for i in items if i['label']=='normal']
    bad = [i for i in items if i['label']=='anomaly']
    groups = [Path(i['image']).stem.split('_')[0] if sheet else i['id'] for i in bad]
    _,g = np.unique(groups, return_inverse=True)
    n = int(g.max()+1)
    idx = np.random.default_rng(88).integers(n, size=(10000,n))
    for name, preds in methods.items():
        scores = [score.score_item(dict(i,mask=None), preds[i['id']], {}) for i in bad]
        a = np.array([r['union_iou'] for r in scores])
        recall = sum(r['inst_hit_0.5'] for r in scores)/sum(r['n_gt'] for r in scores)
        fb = sum(bool(preds[i['id']]) for i in clean)
        curves[name] = np.stack([a, (a>=.5).astype(float)])
        print(f'{name:16} {a.mean():.4f} {(a>=.5).mean():.4f} {recall:.4f} {fb}/{len(clean)}')
    for old,new in pairs:
        diff = curves[new]-curves[old]
        means = np.stack([diff[:,g==j].mean(1) for j in range(n)])
        boot = means[idx].mean(1)
        print(f'{new} vs {old}, paired 95% CI ({n} units)', np.round(np.percentile(boot,[2.5,97.5],axis=0).T,4).tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, default=Path('bench_work'))
    ap.add_argument('--dataset', choices=['mpdd','sheet_metal'], required=True)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    root = args.work
    ds = args.dataset
    sheet = ds=='sheet_metal'
    items = read(root/f'{ds}.jsonl')
    ids = {i['id'] for i in items}
    assert len(ids)==len(items)==(114 if sheet else 458)
    def maps(it, folder):
        return np.load(root/folder/(it['id'].replace('/','__')+'.npy'))
    def load(path):
        return checked(root/path,ids)
    if sheet:
        base = load('repro/dino_small_448_k4_aug_light_calibrated.jsonl')
        methods = dict(calibrated=base, scratch={}, hybrid={})
        for it in items:
            key = it['id']
            boxes = scratches(maps(it,'scratch'))
            methods['scratch'][key] = boxes
            methods['hybrid'][key] = boxes or base[key]
        pairs = [('calibrated','hybrid'), ('calibrated','scratch')]
    else:
        methods = {f'self{k}':load(f'self/self_small_448_k{k}_r1_peak.jsonl') for k in [1,5,20]}
        methods.update(base=load('repro/base_peak.jsonl'), single={}, fusion={})
        pairs = [('self5','single'), ('base','fusion')]
        plain = root/'repro/plain_peak.jsonl'
        if plain.exists():
            methods['plain'] = checked(plain,ids)
            pairs.append(('plain','fusion'))
        for scale in (1,2,4):
            methods[f'input{scale}'] = load(f'input{scale}.jsonl')
            methods[f'refined{scale}'] = {}
            pairs.append((f'input{scale}', f'refined{scale}'))
        for it in items:
            key = it['id']
            m = maps(it,'f448')
            for name,ref in [('single', None), ('fusion', maps(it,'repro/base_maps'))]:
                methods[name][key] = [p for _,p in peaks(m,ref)[:1]]
            for scale in (1,2,4):
                methods[f'refined{scale}'][key] = [refine(b,m) for b in methods[f'input{scale}'][key]]
    for name,preds in methods.items():
        dest = root/f'{ds}.{name}.pred.jsonl'
        dest.write_text(''.join(json.dumps(dict(id=k,boxes=b))+'\n' for k,b in preds.items()))
        checked(dest,ids)
    dev = read(root/f'{ds}.dev.jsonl')
    test = read(root/f'{ds}.test.jsonl')
    assert {i['id'] for i in dev}.isdisjoint(i['id'] for i in test)
    assert {i['id'] for i in dev+test}==ids
    for label,subset in [('test',test),('all',items)]:
        print(ds,label,len(subset),'mIoU ACC@0.5 inst_R@0.5 boxes on clean')
        compare(subset,methods,pairs,sheet)
    if not sheet:
        for cat in sorted({i['category'] for i in items}):
            print(cat)
            compare([i for i in items if i['category']==cat], {k:methods[k] for k in ['base','single','fusion']},[],False)
        print('bracket challenge')
        compare(read(root/'mpdd.challenge.jsonl'), {k:methods[k] for k in ['base','single','fusion']},[],False)


if __name__ == '__main__':
    main()
