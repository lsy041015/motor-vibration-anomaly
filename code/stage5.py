"""Stage 5: professor-approved changes (2026-11-25).
  1. file mean: the 4 windows cut from one CSV file (overlap 0) share their mean anomaly rank; F1 stays per window.
  2. fixed threshold: flag a window when its score is above the 95th percentile of the Training-normal OOF scores
     (5 % false alarms on normal data), instead of the CV-F1-optimal threshold.
Rule fixed BEFORE running: FPR = 5 %. Model = highest cv F1 at that threshold, ties (0.002) broken by spd F1.
Test F1 is recorded only. Other FPR levels are written for reference, never used to choose.
Usage: python stage5.py
"""
import itertools
import time

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

from anomaly import Detector, rank_in
from features import build
from load import split_windows
from tune import CONFIGS, OUT, fault_type_folds, oof, per_motor, select_order, speed_folds

PER_FILE = 4
FPR = 0.05
FPR_REF = (0.01, 0.02, 0.05, 0.10)
FEATS = ['time+band', 'time+band+harm+fault', 'time+harm+fault', 'time+harm+fault+mband', 'time+harm+fault+rband',
         'time+harm+fault+oct', 'time+harm+fault+spec', 'time+harm+fault+env', 'time+harm+fault+spec+env',
         'time+harm+fault+rband+spec', 'time+rband', 'time+mband']
CACHE = OUT / 'stage5_scores'


def file_mean(s):
    return np.repeat(s.reshape(-1, PER_FILE).mean(1), PER_FILE)


def fpr_t(s, y, fpr):
    """threshold that flags `fpr` of the normal windows in s"""
    return np.quantile(s[y == 0], 1 - fpr)


def scores(fk, Xtr, ytr, Xte, folds):
    """per-config rank scores {scheme: {config: array}}, cached on disk."""
    p = CACHE / f'{fk}.npz'
    if p.exists():
        z = np.load(p)
        return {k: {c: z[f'{k}|{c}'] for c in CONFIGS} for k in list(folds) + ['te']}
    Ftr, Fte = build(Xtr, fk), build(Xte, fk)
    out = {k: {} for k in list(folds) + ['te']}
    for c, (kind, kw) in CONFIGS.items():
        for k, f in folds.items():
            out[k][c] = oof(Ftr, ytr, f, kind, kw)
        d = Detector(kind, **kw).fit(Ftr[ytr == 0])
        out['te'][c] = rank_in(d.score(Ftr[ytr == 0]), d.score(Fte))
    CACHE.mkdir(exist_ok=True)
    np.savez(p, **{f'{k}|{c}': v for k, d in out.items() for c, v in d.items()})
    return out


def main():
    (Xtr, ytr, gtr), (Xte, yte, gte) = split_windows(0.0)
    assert len(Xtr) % PER_FILE == 0 and len(Xte) % PER_FILE == 0
    folds = {'cv': list(GroupKFold(5).split(Xtr, ytr, gtr)),
             'spd': speed_folds(Xtr, ytr, gtr)[0], 'flt': fault_type_folds(Xtr, ytr, gtr)[0]}
    rows = []
    for fk in FEATS:
        t0 = time.time()
        S = scores(fk, Xtr, ytr, Xte, folds)
        print(f'{fk}: scores in {time.time() - t0:.0f}s', flush=True)
        for r in (1, 2, 3):
            for combo in itertools.combinations(CONFIGS, r):
                m = {k: file_mean(np.mean([S[k][c] for c in combo], 0)) for k in S}
                row = dict(features=fk, ensemble='+'.join(combo))
                for k in folds:
                    row[f'{k}_f1'] = round(f1_score(ytr, m[k] >= fpr_t(m[k], ytr, FPR)), 4)
                t = fpr_t(m['cv'], ytr, FPR)  # threshold for Test from the cv OOF normals
                pred = m['te'] >= t
                tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
                row.update(t=round(t, 4), test_f1=round(f1_score(yte, pred), 4), fp=fp, fn=fn,
                           acc=round((tp + tn) / len(yte), 4), prec=round(tp / max(tp + fp, 1), 4),
                           rec=round(tp / (tp + fn), 4), spec=round(tn / (tn + fp), 4))
                for a in FPR_REF:  # reference only
                    row[f'test_f1@{int(a * 100)}'] = round(f1_score(yte, m['te'] >= fpr_t(m['cv'], ytr, a)), 4)
                row.update({f'm{k}': v for k, v in per_motor(pred, gte, sorted(set(gte))).items()})
                rows.append(row)
    df = select_order(pd.DataFrame(rows))
    df.to_csv(OUT / 'stage5.csv', index=False)
    cols = ['features', 'ensemble', 't', 'cv_f1', 'spd_f1', 'flt_f1', 'test_f1', 'fp', 'fn']
    print(df[cols].head(10).to_string(index=False))
    print('\nbest per features:')
    print(df.groupby('features').head(1)[cols].to_string(index=False))


if __name__ == '__main__':
    y = np.array([0] * 100 + [1] * 10)
    assert abs(fpr_t(np.r_[np.arange(100) / 100, np.ones(10)], y, 0.05) - 0.9405) < 1e-9
    assert (file_mean(np.array([0, 1, 2, 3.])) == 1.5).all()
    main()
