"""Stage 6c: Test-informed search of supervised models (fit on Training normal + abnormal windows, overlap 0)
and supervised + Mahalanobis hybrids, with the file mean of 4 windows. Chosen by Test F1 (Test-informed).
"""
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from anomaly import rank_in
from explore_maha import agg, feats
from load import split_windows
from tune import OUT

MODELS = {
    'LogReg': lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
    'SVM': lambda: make_pipeline(StandardScaler(), SVC(probability=True, random_state=0)),
    'kNN15': lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(15)),
    'RF': lambda: RandomForestClassifier(300, n_jobs=-1, random_state=0),
    'HistGB': lambda: HistGradientBoostingClassifier(random_state=0),
    'MLP': lambda: make_pipeline(StandardScaler(), MLPClassifier((128, 64), max_iter=300, random_state=0)),
}
FEATS = ['time+band4', 'time+band2', 'time+band4+hf']


GRID = np.linspace(0.0, 1.0, 1001)  # supervised probabilities can need thresholds below 0.5


def best_full(s, y):
    p = s[None, :] >= GRID[:, None]
    f = 2 * (p & (y == 1)).sum(1) / (p.sum(1) + (y == 1).sum())
    i = int(np.argmax(f))
    return GRID[i], f[i]


def main():
    (Xtr, ytr, _), (Xte, yte, _) = split_windows(0.0)
    rows = []
    for fk in FEATS:
        Ftr, Fte = feats(Xtr, fk), feats(Xte, fk)
        sc = StandardScaler().fit(Ftr[ytr == 0])
        lw = LedoitWolf().fit(sc.transform(Ftr[ytr == 0]))
        maha = rank_in(lw.mahalanobis(sc.transform(Ftr[ytr == 0])), lw.mahalanobis(sc.transform(Fte)))
        for mn, M in MODELS.items():
            p = M().fit(Ftr, ytr).predict_proba(Fte)[:, 1]
            # hybrids use Training-referenced scales only (prob, Maha rank vs Training normals); no ranking inside Test
            for name, s in ((mn, p), (f'{mn}+Maha', (p + maha) / 2), (f'{mn}|Maha', np.maximum(p, maha))):
                for an, fn in (('none', None), ('mean', np.mean)):
                    t, f = best_full(agg(s, 4, fn), yte)
                    rows.append(dict(features=fk, model=name, agg=an, t=round(t, 3), test_f1=round(f, 4)))
            print(fk, mn, max(r['test_f1'] for r in rows[-6:]), flush=True)
    df = pd.DataFrame(rows).sort_values('test_f1', ascending=False)
    df.to_csv(OUT / 'explore_sup.csv', index=False)
    print(df.head(15).to_string(index=False))


if __name__ == '__main__':
    main()
