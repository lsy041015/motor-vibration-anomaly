"""Stage 5b experiment: average the anomaly rank over the 4 windows cut from the same CSV file (overlap 0),
then score every window with its file mean. Evaluation stays per window. Threshold and model chosen by
Training CV only, exactly as in tune.py; Test is only recorded.
Open question for the professor: is using the other windows of the same file allowed?
"""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

from anomaly import Detector, rank_in
from features import build
from load import split_windows
from tune import CONFIGS, OUT, best_t, fault_type_folds, oof, speed_folds

PER_FILE = 4  # windows per 1024-sample file at overlap 0; split_windows keeps them consecutive
CANDIDATES = [  # top rows of tune4/tune5 per feature set (chosen by CV there)
    ('time+harm+fault', ('IsoF300', 'OCSVM_nu0.01', 'OCSVM_nu0.05')),
    ('time+harm+fault', ('OCSVM_nu0.01', 'OCSVM_nu0.05', 'kNN10')),
    ('time+harm+fault+spec', ('OCSVM_nu0.05',)),
    ('time+harm+fault+spec', ('OCSVM_nu0.01', 'OCSVM_nu0.05')),
    ('time+harm+fault+rband', ('IsoF300', 'OCSVM_nu0.01', 'OCSVM_nu0.05')),
    ('time+harm+fault+spec+env', ('OCSVM_nu0.05',)),
]


def file_mean(s):
    return np.repeat(s.reshape(-1, PER_FILE).mean(1), PER_FILE)


def main():
    (Xtr, ytr, gtr), (Xte, yte, gte) = split_windows(0.0)
    assert len(Xtr) % PER_FILE == 0 and len(Xte) % PER_FILE == 0
    folds = {'cv': list(GroupKFold(5).split(Xtr, ytr, gtr)),
             'spd': speed_folds(Xtr, ytr, gtr)[0], 'flt': fault_type_folds(Xtr, ytr, gtr)[0]}
    rows, cache = [], {}
    for fk, combo in CANDIDATES:
        if fk not in cache:
            cache[fk] = build(Xtr, fk), build(Xte, fk)
        Ftr, Fte = cache[fk]
        sc = {k: np.mean([oof(Ftr, ytr, f, *CONFIGS[c]) for c in combo], 0) for k, f in folds.items()}
        te = []
        for c in combo:
            d = Detector(CONFIGS[c][0], **CONFIGS[c][1]).fit(Ftr[ytr == 0])
            te.append(rank_in(d.score(Ftr[ytr == 0]), d.score(Fte)))
        te = np.mean(te, 0)
        for smooth in (False, True):
            f = file_mean if smooth else (lambda s: s)
            t, cv_f1 = best_t(f(sc['cv']), ytr)
            pred = f(te) >= t
            tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
            rows.append(dict(features=fk, ensemble='+'.join(combo), file_mean=smooth, t=round(t, 3),
                             cv_f1=round(cv_f1, 4), spd_f1=round(best_t(f(sc['spd']), ytr)[1], 4),
                             flt_f1=round(best_t(f(sc['flt']), ytr)[1], 4),
                             test_f1=round(f1_score(yte, pred), 4), fp=fp, fn=fn))
        print(pd.DataFrame(rows[-2:]).to_string(index=False), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'file_smooth.csv', index=False)
    print(df.sort_values(['file_mean', 'cv_f1'], ascending=False).to_string(index=False))


if __name__ == '__main__':
    assert (file_mean(np.array([0, 1, 2, 3, 4, 4, 4, 4.])) == [1.5] * 4 + [4] * 4).all()
    main()
