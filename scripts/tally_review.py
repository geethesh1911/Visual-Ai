"""Count blind preferences. These are review votes, not measured IoU."""
from collections import Counter
from pathlib import Path
import argparse
import csv


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    out = {row['id']:row for row in rows}
    if len(out)!=len(rows):
        raise ValueError('Repeated review ID')
    return out


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('votes', type=Path, help='votes.csv in the matching review folder')
    args = ap.parse_args()
    votes = read(args.votes)
    key = read(args.votes.parent/'key.csv')
    counts = Counter()
    for i,row in votes.items():
        v = row['vote']
        if i not in key or v not in ['A','B','Tie','Neither','Unsure']:
            ap.error('Unrecognized vote or ID')
        if v in ['A','B']:
            v = 'Suggested' if v==key[i]['proposal'] else 'Original'
        counts[v] += 1
    print('Reviewed',len(votes),'of',len(key),'proposed changes')
    for name in ['Suggested','Original','Tie','Neither','Unsure']:
        print(name,counts[name])
