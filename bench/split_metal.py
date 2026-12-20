"""Lock development subsets before decoding predictions. Keep the bracket challenge out."""
from pathlib import Path
import json
import random
import collections
import argparse


def partition(items, challenge):
    rng = random.Random(121)
    groups = collections.defaultdict(list)
    for it in items:
        if it["id"] not in challenge:
            groups[it['category'], it['label']].append(it['id'])
    dev = set()
    for (category, _), group in groups.items():
        if category == "sheet_metal":
            dev.update(i for i in group if int(i.split('/')[-1].split('_')[0]) < (6 if len(group)>24 else 2))
        else:
            dev.update(rng.sample(group, len(group)//4))
    return dev


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('manifest', type=Path)
    ap.add_argument('--challenge', type=Path)
    a = ap.parse_args()
    items = [json.loads(l) for l in a.manifest.read_text().splitlines()]
    challenge = set()
    if a.challenge:
        challenge = {json.loads(l)['id'] for l in a.challenge.read_text().splitlines()[:30]}
    dev = partition(items, challenge)
    for key, subset in [('dev', dev), ('test', {i['id'] for i in items}-dev), ('challenge', challenge)]:
        if subset:
            path = a.manifest.with_suffix('.'+key+'.jsonl')
            path.write_text(''.join(json.dumps(i)+'\n' for i in items if i['id'] in subset))
            print(path, len(subset))
