"""Run the SMS model comparison on two local, labelled CSV files."""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

LABELS = ('normal', 'spam', 'smishing')
SEED = 100


def read(path):
    texts, targets = [], []
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = csv.DictReader(f)
        if rows.fieldnames != ['text', 'label']:
            raise ValueError('Expected text,label headers')
        for row in rows:
            if None in row or not (row['text'] or '').strip() or row['label'] not in LABELS:
                raise ValueError(f'Invalid input at line {rows.line_num}')
            texts.append(row['text'])
            targets.append(LABELS.index(row['label']))
    if set(targets) != {0, 1, 2}:
        raise ValueError('Both splits need all three labels')
    return np.array(texts), np.array(targets)


def features(key, train, other):
    word = key[0] == 'w'
    vec = TfidfVectorizer(
        analyzer='word' if word else 'char', ngram_range=(int(key[1]), int(key[2])),
        min_df=1 if word else 2, max_features=100000 if word else 200000,
        strip_accents='unicode', sublinear_tf=True, max_df=.995)
    return vec.fit_transform(train), vec.transform(other)


def svm(c, balanced=False):
    return LinearSVC(C=c, class_weight='balanced' if balanced else None,
                     max_iter=5000, random_state=SEED)


def tune(key, texts, targets, folds):
    scores = {c: [] for c in (1, 4, 8)}
    for train, check in folds:
        # Each fold gets its own vocabulary and document frequencies.
        x, v = features(key, texts[train], texts[check])
        for c in scores:
            pred = svm(c, key == 'c26').fit(x, targets[train]).predict(v)
            scores[c].append(balanced_accuracy_score(targets[check], pred))
    return scores


def normalized(text):
    return ' '.join(text.lower().split())


def experiment(train, valid):
    texts, y = train
    messages, truth = valid
    if min(np.bincount(y)) < 3:
        raise ValueError('Three-fold CV needs at least three examples per class')
    seen = {normalized(t) for t in texts}
    unseen = np.array([normalized(m) not in seen for m in messages])
    folds = list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(texts, y))
    matrices, scores, scaled = [], [], []

    def record(name, pred):
        for group, mask in [('all', slice(None)), ('unseen', unseen)]:
            cm = confusion_matrix(truth[mask], pred[mask], labels=[0, 1, 2])
            matrices.extend((name, group, label, *row) for label, row in zip(LABELS, cm))

    for key in ('w12', 'w13', 'c16', 'c26'):
        x, v = features(key, texts, messages)
        for clf, model in [('svm', svm(4)), ('lr', LogisticRegression(C=8, max_iter=3000)),
                           ('nb', ComplementNB(alpha=.01))]:
            record(f'{key}-{clf}', model.fit(x, y).predict(v))
        if key.startswith('w'):
            continue
        grid = tune(key, texts, y, folds)
        scores.extend((key, c, *values) for c, values in grid.items())
        best = max(grid, key=lambda c: np.mean(grid[c]))
        if key == 'c26':
            record('control', svm(best).fit(x, y).predict(v))
        margins = svm(best, key == 'c26').fit(x, y).decision_function(v)
        record(key, margins.argmax(axis=1))
        # A validation-dependent heuristic. These scores are not probabilities.
        scaled.append(margins / (margins.std(axis=0) + 1e-9))
    record('fusion', (scaled[0] + scaled[1]).argmax(axis=1))
    return matrices, scores


def run(train, valid, out):
    if train.resolve() == valid.resolve() or train.samefile(valid):
        raise ValueError('Provide distinct train and validation files')
    if out.exists():
        raise FileExistsError('Choose a new output folder')
    matrices, scores = experiment(read(train), read(valid))
    out.mkdir(parents=True, exist_ok=False)
    for name, header, rows in [
        ('counts', ['model', 'subset', 'actual', *LABELS], matrices),
        ('cv', ['model', 'C', 'fold1', 'fold2', 'fold3'], scores)
    ]:
        with (out / (name + '.csv')).open('x', encoding='utf-8', newline='') as f:
            writer = csv.writer(f, lineterminator='\n')
            writer.writerow(header)
            writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('train', type=Path)
    parser.add_argument('validation', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.train, args.validation, args.out)
    print(f'Wrote aggregate counts and CV scores to {args.out}')
