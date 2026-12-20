"""Build a local viewer for every reserved defective MPDD image and optional diagnostic examples."""
import argparse
from pathlib import Path
import json
import os
from urllib.parse import quote
import score

def relative(path, out):
    return quote(Path(os.path.relpath(path,out.parent)).as_posix())


def build(root,out,examples):
    preds = {name:score.load_preds(root/f'mpdd.{name}.pred.jsonl') for name in
             ('self5','single','plain','fusion','input2','refined2')}
    rows = []
    for line in (root/'mpdd.test.jsonl').read_text().splitlines():
        it = json.loads(line)
        if it['label']!='anomaly':
            continue
        rec = dict(name=it['category'].replace('_',' ').title(),img=relative(it['image'],out),gt=it['gt_boxes'])
        for k,values in preds.items():
            p = values[it['id']]
            rec[k] = [p,round(score.score_item(dict(it,mask=None),p,{})['union_iou'],4)]
        rows.append(rec)
    extra = [] if not examples else json.loads(examples.read_text())
    for rec in extra:
        rec['img'] = relative(rec['img'],out)
    html = Path(__file__).with_name('inspect_metal.html').read_text(encoding='utf8')
    payload = json.dumps([rows,extra]).replace('<','\\u003c')
    out.write_text(html.replace('/*DATA*/[]',payload),encoding='utf8')


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path('bench_work'))
    ap.add_argument('--out',type=Path,default=Path('Box-results.html'))
    ap.add_argument('--examples',type=Path)
    a = ap.parse_args()
    build(a.root,a.out,a.examples)
