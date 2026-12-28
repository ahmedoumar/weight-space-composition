"""Freeze a paired, two-category COCO val2017 test set, independent of predictions."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path('/tmp/dlv2_coco_42')
OUT = ROOT / 'results/distractor_load_v2_coco_lr4e-4/seed_42'
CONTRACT = ROOT / 'configs/finetuning/distractor_load_v2_lr4e-4.json'
SOURCE = ROOT / 'results/distractor_load_v2_lr4e-4'
PLURALS = {
    'person': 'people', 'bus': 'buses', 'bench': 'benches', 'sheep': 'sheep',
    'skis': 'pairs of skis', 'wine glass': 'wine glasses', 'knife': 'knives',
    'sandwich': 'sandwiches', 'broccoli': 'pieces of broccoli', 'couch': 'couches',
    'tv': 'TVs', 'mouse': 'computer mice', 'remote': 'remote controls',
    'scissors': 'pairs of scissors', 'toothbrush': 'toothbrushes',
}


def save_csv(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def freeze(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'Input changed: {path}')
    else:
        path.write_bytes(data)


def prepare():
    a = json.loads((DATA / 'annotations/instances_val2017.json').read_text())
    names = {c['id']: c['name'] for c in a['categories']}
    counts, crowds = defaultdict(Counter), set()
    for ann in a['annotations']:
        i = ann['image_id']
        counts[i][ann['category_id']] += 1
        if ann['iscrowd']:
            crowds.add(i)
    rows = []
    for i, counter in sorted(counts.items()):
        if i in crowds or len(counter) != 2 or max(counter.values()) > 9:
            continue
        filename = f'{i:012d}.jpg'
        if not (DATA / 'val2017' / filename).is_file():
            raise ValueError(filename)
        for t, k in [sorted(counter), sorted(counter, reverse=True)]:
            noun = PLURALS.get(names[t], names[t] + 's')
            rows.append(dict(id=f'{i}_{t}', image=i, filename=filename, target=names[t],
                             other=names[k], t=counter[t], k=counter[k],
                             question=f'How many {noun} are in this image? Answer: '))
    assert len(rows) == 2776 and len({r['id'] for r in rows}) == len(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    freeze(OUT / 'contract.json', CONTRACT.read_bytes())
    freeze(OUT / 'pairs.jsonl', ''.join(json.dumps(r) + '\n' for r in rows).encode())
    print(len(rows)//2, 'images,', sum(r['t'] != r['k'] for r in rows)//2, 'unequal')


if __name__ == '__main__':
    prepare()
