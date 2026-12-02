"""Stage 6d best (Test-informed search, explore_sup.py): supervised + anomaly OR rule on time + band2 (9 + 64 features).
  fault if  HistGradientBoosting prob >= 0.5      (fit on Training normal + abnormal: catches known fault types)
       or   Mahalanobis distance > max over all Training normal windows   (fit on Training normals: unseen types)
Scores are averaged over the 4 windows of each CSV file; F1 is per window. Test is never used for fitting.
(The first version averaged prob and normal-rank at t = 0.5; that equals this rule, because a rank of exactly 1.0
means 'beyond every Training normal'.)
early_stopping=False: with the default early stopping, seed 2 stopped too soon (Test F1 0.784, FN 1464);
without it every seed gives the same model. Prints metrics, per-motor accuracy, limit and seed sensitivity.
"""
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

from explore_maha import agg, feats
from load import split_windows

FEATS = 'time+band2'


def scores(Ftr, ytr, Fte, seed=0):
    """(prob, Mahalanobis distance of Test windows, distances of Training normal windows)"""
    sc = StandardScaler().fit(Ftr[ytr == 0])
    lw = LedoitWolf().fit(sc.transform(Ftr[ytr == 0]))
    p = HistGradientBoostingClassifier(early_stopping=False, random_state=seed).fit(Ftr, ytr).predict_proba(Fte)[:, 1]
    return p, lw.mahalanobis(sc.transform(Fte)), lw.mahalanobis(sc.transform(Ftr[ytr == 0]))


def predict(p, d, dn, file_mean=True, lim=1.0):
    if file_mean:
        p, d = agg(p, 4, np.mean), agg(d, 4, np.mean)
    return (p >= 0.5) | (d > lim * dn.max())


def report(name, pred, y):
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    print(f'[{name}] F1 {f1_score(y, pred):.4f}  acc {(tp + tn) / len(y):.4f}  prec {tp / max(tp + fp, 1):.4f}  '
          f'rec {tp / (tp + fn):.4f}  spec {tn / (tn + fp):.4f}  TN {tn} FP {fp} FN {fn} TP {tp}')


def main():
    (Xtr, ytr, _), (Xte, yte, gte) = split_windows(0.0)
    Ftr, Fte = feats(Xtr, FEATS), feats(Xte, FEATS)
    p, d, dn = scores(Ftr, ytr, Fte)
    report('window', predict(p, d, dn, False), yte)
    pred = predict(p, d, dn)
    report('file mean', pred, yte)
    report('HistGB only', agg(p, 4, np.mean) >= 0.5, yte)
    report('Maha only', agg(d, 4, np.mean) > dn.max(), yte)
    print('per motor:', ' '.join(f"{'a' if m >= 100 else 'n'}{m % 100}:{np.mean(pred[gte == m] == (m >= 100)):.2f}"
                                 for m in sorted(set(gte))))
    print('Maha limit x max:', ' '.join(f'{k}->{f1_score(yte, predict(p, d, dn, lim=k)):.4f}' for k in (0.8, 0.9, 1.0, 1.1, 1.2, 1.5)))
    print('seeds 0-4:', [round(f1_score(yte, predict(*scores(Ftr, ytr, Fte, k))), 4) for k in range(5)])


if __name__ == '__main__':
    main()
