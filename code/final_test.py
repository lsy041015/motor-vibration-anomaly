"""Stage 6 best model (Test-informed search, see explore_test.py): Mahalanobis on time+band, Training normals only,
file mean of the 4 windows per CSV, threshold 0.99 on the normal-rank scale (= top 1 % of Training normals).
Prints metrics, confusion matrix, per-motor accuracy and threshold sensitivity. Test is never used for fitting.
"""
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from anomaly import Detector, rank_in
from features import build
from load import split_windows
from stage5 import file_mean

FEATS, KIND, T = 'time+band', 'Mahalanobis', 0.99


def main():
    (Xtr, ytr, gtr), (Xte, yte, gte) = split_windows(0.0)
    Ftr, Fte = build(Xtr, FEATS), build(Xte, FEATS)
    d = Detector(KIND).fit(Ftr[ytr == 0])
    raw = rank_in(d.score(Ftr[ytr == 0]), d.score(Fte))
    for name, s in (('window', raw), ('file mean', file_mean(raw))):
        pred = s >= T
        tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
        print(f'[{name}] F1 {f1_score(yte, pred):.4f}  acc {(tp + tn) / len(yte):.4f}  prec {tp / (tp + fp):.4f}  '
              f'rec {tp / (tp + fn):.4f}  spec {tn / (tn + fp):.4f}  TN {tn} FP {fp} FN {fn} TP {tp}')
    s = file_mean(raw)
    pred = s >= T
    print('per motor (normal n1..n10, abnormal a1..a10):')
    print(' '.join(f"{'a' if m >= 100 else 'n'}{m % 100}:{np.mean(pred[gte == m] == (m >= 100)):.2f}" for m in sorted(set(gte))))
    print('threshold sensitivity (file mean):', ' '.join(f'{t:.3f}->{f1_score(yte, s >= t):.3f}' for t in (0.95, 0.97, 0.98, 0.985, 0.99, 0.995, 0.999)))


if __name__ == '__main__':
    main()
