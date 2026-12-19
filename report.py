"""Check and summarise three-class validation counts. Standard library only."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
CLASSES = ('normal', 'spam', 'smishing')
MODELS = [f'{key}-{m}' for key in ('w12', 'w13', 'c16', 'c26')
          for m in ('svm', 'lr', 'nb')] + ['control', 'c16', 'c26', 'fusion']


def read_csv(path, columns):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        if next(reader, []) != columns:
            raise ValueError(f'Unexpected columns in {path.name}')
        yield from reader


def metrics(cm):
    """Rows are true classes. A warning combines spam and phishing predictions."""
    if len(cm) != 3 or any(len(r) != 3 or any(type(v) is not int or v < 0 for v in r)
                           for r in cm):
        raise ValueError('Expected a 3 by 3 grid of nonnegative integers')
    totals = list(map(sum, cm))
    if not all(totals):
        raise ValueError('Recall requires examples of every class')
    n = sum(totals)
    recalls = [r[i] / totals[i] for i, r in enumerate(cm)]
    normal = totals[0]
    unwanted = n - normal
    false = normal - cm[0][0]
    missed = cm[1][0] + cm[2][0]
    flagged = unwanted - missed
    swaps = cm[1][2] + cm[2][1]
    return dict(cm=cm, totals=totals, n=n, recalls=recalls, balanced=mean(recalls),
                accuracy=(n - false - missed - swaps) / n, false=false, missed=missed,
                swaps=swaps, unwanted=unwanted, flagged=flagged,
                warning_recall=flagged / unwanted, false_rate=false / normal)


def study(folder=ROOT):
    counts = {k: {m: {} for m in MODELS} for k in ('all', 'unseen')}
    cols = ['model', 'subset', 'actual', *CLASSES]
    for model, part, label, a, b, c in read_csv(folder/'counts.csv', cols):
        if part not in counts or model not in MODELS or label not in CLASSES:
            raise ValueError('Unknown model, subset or class')
        block = counts[part][model]
        if label in block:
            raise ValueError('Duplicate class row')
        block[label] = [int(a), int(b), int(c)]
    results = {}
    for part, models in counts.items():
        results[part] = {}
        for model, rows in models.items():
            if len(rows) != 3:
                raise ValueError('Missing class row')
            results[part][model] = metrics([rows[c] for c in CLASSES])
        if len({tuple(m['totals']) for m in results[part].values()}) != 1:
            raise ValueError('Model supports differ')
    for key in MODELS:
        for i, j in ((i, j) for i in range(3) for j in range(3)):
            if results['unseen'][key]['cm'][i][j] > results['all'][key]['cm'][i][j]:
                raise ValueError('Subset count exceeds full count')

    cv = {'c16': {}, 'c26': {}}
    for key, c, *values in read_csv(folder/'cv.csv', ['model', 'C', 'fold1', 'fold2', 'fold3']):
        if key not in cv or c not in ('1', '4', '8') or c in cv[key]:
            raise ValueError('Unexpected CV configuration')
        scores = list(map(float, values))
        if len(scores) != 3 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in scores):
            raise ValueError('Invalid fold scores')
        cv[key][c] = mean(scores)
    if any(len(v) != 3 for v in cv.values()):
        raise ValueError('Missing CV result')
    results['cv'] = cv
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT)
    args = parser.parse_args()
    data = study(args.data)
    for key, grid in data['cv'].items():
        print(key, 'selected C', max(sorted(grid), key=grid.get))
    for part in ('all', 'unseen'):
        m = data[part]['fusion']
        print(part, m['n'], 'messages')
        print(f"Balanced accuracy {m['balanced']:.2%} | Accuracy {m['accuracy']:.2%}")
        print(f"Warnings {m['flagged']}/{m['unwanted']} | Misses {m['missed']} | "
              f"False alarms {m['false']}/{m['totals'][0]} | Subtype swaps {m['swaps']}")
