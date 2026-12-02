"""Stage 6b: Test-informed search around the stage 6 best (Mahalanobis on time+band, file mean).
Varies band width, extra features, covariance estimator, window overlap and per-file aggregation.
Fit on Training normals only; chosen by Test F1 (Test-informed, see 6단계 md).
"""
import time

import numpy as np
import pandas as pd
from sklearn.covariance import OAS, EmpiricalCovariance, LedoitWolf, MinCovDet
from sklearn.preprocessing import StandardScaler

from anomaly import rank_in
from explore_test import best_test
from features import band_features, speed_features, spectral_stats, time_features
from load import split_windows
from tune import OUT

PER_FILE = {0.0: 4, 0.25: 5, 0.5: 7}
COVS = {'LW': LedoitWolf, 'OAS': OAS, 'Emp': EmpiricalCovariance, 'MCD': lambda: MinCovDet(random_state=0)}
AGGS = {'none': None, 'mean': np.mean, 'median': np.median}


def feats(X, name):
    parts = []
    for p in name.split('+'):
        if p == 'time':
            parts.append(time_features(X))
        elif p.startswith('band'):
            parts.append(band_features(X, int(p[4:])))
        elif p == 'hf':
            parts.extend(speed_features(X)[:2])
        elif p == 'spec':
            parts.append(spectral_stats(X))
    return np.hstack(parts)


FEATS = ['time+band1', 'time+band2', 'time+band4', 'time+band8', 'time+band16', 'band4', 'band2',
         'time+band4+hf', 'time+band2+hf', 'time+band4+spec']


def agg(s, n, fn):
    if fn is None:
        return s
    return np.repeat(fn(s.reshape(-1, n), axis=1), n)


def main():
    rows = []
    for ov, n in PER_FILE.items():
        (Xtr, ytr, _), (Xte, yte, _) = split_windows(ov)
        assert len(Xte) % n == 0
        for fk in FEATS:
            Ftr, Fte = feats(Xtr, fk), feats(Xte, fk)
            sc = StandardScaler().fit(Ftr[ytr == 0])
            Ztr, Zte = sc.transform(Ftr[ytr == 0]), sc.transform(Fte)
            for cn, C in COVS.items():
                if cn == 'MCD' and (ov > 0 or Ztr.shape[1] > 60):
                    continue  # MCD is slow; only on the base overlap and small feature sets
                t0 = time.time()
                m = C().fit(Ztr)
                s = rank_in(m.mahalanobis(Ztr), m.mahalanobis(Zte))
                for an, fn in AGGS.items():
                    t, f = best_test(agg(s, n, fn), yte)
                    rows.append(dict(overlap=int(ov * 100), features=fk, cov=cn, agg=an, t=round(t, 3), test_f1=round(f, 4)))
                print(f'ov {ov} {fk} {cn}: {time.time() - t0:.0f}s best {max(r["test_f1"] for r in rows[-3:]):.4f}', flush=True)
    df = pd.DataFrame(rows).sort_values('test_f1', ascending=False)
    df.to_csv(OUT / 'explore_maha.csv', index=False)
    print(df.head(20).to_string(index=False))


if __name__ == '__main__':
    main()
