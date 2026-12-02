"""Extra evidence for the final report (results/report/extra.json). Nothing here changes the final model.
Training-motor CV is the evidence; Test F1 (per CSV file) is recorded next to it only.
  band  : FFT band width 1/2/4/8/16 bins with the same two rules
  nomean: the 73 features without the window mean (1st meeting: "the mean carries no meaning")
  limit : Mahalanobis limit = max vs high percentiles of the Training-normal distances
  ci    : motor-level bootstrap interval of the Test F1 (resample the 10 normal and 10 abnormal Test motors)
  imp   : permutation importance of the HistGB rule on a held-out Training-motor fold
Usage: python report_extra.py <folder with final_model.py>
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

sys.path.append(sys.argv[1])
import final_model as M  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / 'results' / 'report'
FS = 401.9
TIME = ['평균', '표준편차', 'RMS', '최대 절댓값', 'peak-to-peak', 'crest factor', '첨도', '왜도', '영점 교차율']


def bands(X, w):
    Xc = X - X.mean(1, keepdims=True)
    mag = np.abs(np.fft.rfft(Xc, axis=1)) / X.shape[1]
    return np.log1p(mag[:, :128].reshape(len(X), 128 // w, w).mean(2) * 100)


def f1_file(pred, y):
    return float(f1_score(y[::4], pred[::4]))


def predict(model, F, limit=None):
    sc, lw, hgb, mx = model
    return (M.file_mean(hgb.predict_proba(F)[:, 1]) >= 0.5) | (M.file_mean(lw.mahalanobis(sc.transform(F))) > (limit or mx))


def limit_at(model, F, y, q):
    sc, lw, _, _ = model
    return float(np.percentile(lw.mahalanobis(sc.transform(F[y == 0])), q))


def evaluate(Ftr, ytr, gtr, Fte, yte, q=None):
    """(Training-motor 5-fold CV F1, Test F1), both per CSV file. q = percentile for the limit (None = max)."""
    o = np.zeros(len(ytr), bool)
    for tr, va in GroupKFold(5).split(Ftr, ytr, gtr):
        m = M.fit(Ftr[tr], ytr[tr])
        o[va] = predict(m, Ftr[va], q and limit_at(m, Ftr[tr], ytr[tr], q))
    m = M.fit(Ftr, ytr)
    return round(f1_file(o, ytr), 4), round(f1_file(predict(m, Fte, q and limit_at(m, Ftr, ytr, q)), yte), 4)


def main():
    x, yf, mf = M.load()
    X = x.reshape(-1, M.WIN)
    F = M.features(X)
    assert np.allclose(F[:, 9:], bands(X, 2))
    y, motor = np.repeat(yf, 4), np.repeat(mf, 4)
    te = motor <= 10
    g = y * 100 + motor
    ytr, gtr, yte, gte = y[~te], g[~te], y[te], g[te]
    out = {}

    out['band'] = {}
    for w in (1, 2, 4, 8, 16):
        Fw = np.hstack([F[:, :9], bands(X, w)])
        cv, t = evaluate(Fw[~te], ytr, gtr, Fw[te], yte)
        out['band'][w] = dict(n=Fw.shape[1], hz=round(w * FS / M.WIN, 1), cv=cv, test=t)
        print('band', w, out['band'][w], flush=True)

    cv, t = evaluate(F[~te][:, 1:], ytr, gtr, F[te][:, 1:], yte)
    out['nomean'] = dict(cv=cv, test=t)
    print('nomean', out['nomean'], flush=True)

    out['limit'] = {}
    for name, q in (('max', None), ('99.9', 99.9), ('99.5', 99.5), ('99', 99.0)):
        cv, t = evaluate(F[~te], ytr, gtr, F[te], yte, q)
        out['limit'][name] = dict(cv=cv, test=t)
        print('limit', name, out['limit'][name], flush=True)

    pred = M.predict(M.fit(F[~te], ytr), F[te])
    rng = np.random.default_rng(0)
    nm, am = np.unique(gte[yte == 0]), np.unique(gte[yte == 1])
    idx = {k: np.where(gte == k)[0] for k in np.concatenate([nm, am])}
    boot = []
    for _ in range(2000):
        i = np.concatenate([idx[k] for k in np.concatenate([rng.choice(nm, len(nm)), rng.choice(am, len(am))])])
        boot.append(f1_file(pred[i], yte[i]))
    out['ci'] = dict(lo=round(float(np.percentile(boot, 2.5)), 3), hi=round(float(np.percentile(boot, 97.5)), 3), n=2000)
    print('ci', out['ci'], flush=True)

    tr, va = next(iter(GroupKFold(5).split(F[~te], ytr, gtr)))
    hgb = M.fit(F[~te][tr], ytr[tr])[2]
    r = permutation_importance(hgb, F[~te][va], ytr[va], scoring='f1', n_repeats=5, random_state=0)
    names = TIME + [f'{2 * k * FS / M.WIN:.0f}~{(2 * k + 2) * FS / M.WIN:.0f} Hz 대역' for k in range(64)]
    top = np.argsort(r.importances_mean)[::-1][:8]
    out['imp'] = [[names[i], round(float(r.importances_mean[i]), 4)] for i in top]
    print('imp', out['imp'], flush=True)
    (OUT / 'extra.json').write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
