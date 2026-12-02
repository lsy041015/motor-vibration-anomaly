"""Stage 6 (user request 2026-11-25): exploratory search that IGNORES the CV-only selection rule.
Detectors are still fit on Training normals only (Test is never trained on), but feature set, ensemble,
file mean and threshold are chosen by Test F1. Results are Test-informed: report them as such.
Uses the cached rank scores from stage5.py (results/stage5_scores/*.npz).
"""
import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from load import split_windows
from stage5 import CACHE, FEATS, PER_FILE, file_mean
from tune import CONFIGS, OUT

GRID = np.linspace(0.5, 1.0, 501)


def best_test(s, y):
    """vectorised F1 over GRID; same result as looping f1_score."""
    p = s[None, :] >= GRID[:, None]
    tp = (p & (y == 1)).sum(1)
    f = 2 * tp / (p.sum(1) + (y == 1).sum())
    i = int(np.argmax(f))
    return GRID[i], f[i]


def main():
    (_, ytr, _), (_, yte, gte) = split_windows(0.0)
    rows = []
    for fk in FEATS:
        z = np.load(CACHE / f'{fk}.npz')
        te = {c: z[f'te|{c}'] for c in CONFIGS}
        for r in (1, 2, 3):
            for combo in itertools.combinations(CONFIGS, r):
                s = np.mean([te[c] for c in combo], 0)
                for fm in (False, True):
                    t, f = best_test(file_mean(s) if fm else s, yte)
                    rows.append(dict(features=fk, ensemble='+'.join(combo), file_mean=fm, t=round(t, 3), test_f1=round(f, 4)))
        print(fk, 'done', flush=True)
    df = pd.DataFrame(rows).sort_values('test_f1', ascending=False)
    df.to_csv(OUT / 'explore_test.csv', index=False)
    print(df.head(15).to_string(index=False))
    print('\nbest per features:')
    print(df.groupby('features').head(1).to_string(index=False))


if __name__ == '__main__':
    main()
