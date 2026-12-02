import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import kurtosis, skew
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

WIN, PER_FILE = 256, 4
TEST_MOTORS = 10


def load(data=None):
    if data is None:
        z = np.load(Path(__file__).with_name('signals.npz'))
        return z['x'], z['y'], z['motor']
    x, y, motor = [], [], []
    for label, cls in enumerate(('normal', 'abnormal')):
        for m in range(1, 41):
            files = sorted(Path(data).glob(f'*/{cls}/{m}/time_vib/*.csv'))
            assert files, f'no CSV files for {cls} motor {m} in {data}'
            for f in files:
                x.append(np.loadtxt(f, delimiter=',')[:, 1])
                assert len(x[-1]) == WIN * PER_FILE, f'{f}: {len(x[-1])} samples, expected {WIN * PER_FILE}'
                y.append(label)
                motor.append(m)
    return np.stack(x).astype(np.float32), np.array(y), np.array(motor)


def features(X):
    Xc = X - X.mean(1, keepdims=True)
    rms, peak = np.sqrt((X ** 2).mean(1)), np.abs(X).max(1)
    zc = (np.diff(np.sign(Xc), axis=1) != 0).mean(1)
    mag = np.abs(np.fft.rfft(Xc, axis=1)) / X.shape[1]
    band = np.log1p(mag[:, :128].reshape(len(X), 64, 2).mean(2) * 100)
    return np.column_stack([X.mean(1), X.std(1), rms, peak, X.max(1) - X.min(1), peak / (rms + 1e-12),
                            kurtosis(X, axis=1), skew(X, axis=1), zc, band])


def file_mean(s):
    assert len(s) % PER_FILE == 0, 'scores must cover whole files (4 windows each)'
    return np.repeat(s.reshape(-1, PER_FILE).mean(1), PER_FILE)


def fit(F, y):
    sc = StandardScaler().fit(F[y == 0])
    lw = LedoitWolf().fit(sc.transform(F[y == 0]))
    hgb = HistGradientBoostingClassifier(early_stopping=False, random_state=0).fit(F, y)
    return sc, lw, hgb, lw.mahalanobis(sc.transform(F[y == 0])).max()


def predict(model, F):
    sc, lw, hgb, limit = model
    return (file_mean(hgb.predict_proba(F)[:, 1]) >= 0.5) | (file_mean(lw.mahalanobis(sc.transform(F))) > limit)


def main():
    t0 = time.perf_counter()
    x, y, motor = load(sys.argv[1] if len(sys.argv) > 1 else None)
    assert x.shape[1] == WIN * PER_FILE
    F = features(x.reshape(-1, WIN))
    y, motor = np.repeat(y, PER_FILE), np.repeat(motor, PER_FILE)
    te = motor <= TEST_MOTORS
    pred, yt = predict(fit(F[~te], y[~te]), F[te])[::PER_FILE], y[te][::PER_FILE]
    tn, fp, fn, tp = confusion_matrix(yt, pred).ravel()
    print(f'Test F1 (CSV) {f1_score(yt, pred):.4f}  TN {tn} FP {fp} FN {fn} TP {tp}  ({time.perf_counter() - t0:.1f} s)')
    g = yt * 100 + motor[te][::PER_FILE]
    print('per motor:', ' '.join(f"{'a' if k >= 100 else 'n'}{k % 100}:{np.mean(pred[g == k] == (k >= 100)):.2f}"
                                 for k in np.unique(g)))


if __name__ == '__main__':
    main()
