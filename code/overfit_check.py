"""Overfitting diagnostics for the submitted final model (diagnostic only: nothing here selects or tunes the model).
Usage: python overfit_check.py <submission folder with final_model.py and signals.npz>
Writes results/report/overfit.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, sys.argv[1])
import final_model as fm  # noqa: E402

P = fm.PER_FILE
x, y, motor = fm.load()
F = fm.features(x.reshape(-1, fm.WIN))
yw, mw = np.repeat(y, P), np.repeat(motor, P)
gw = yw * 100 + mw  # one group per physical motor (normal m and abnormal m are different motors)
te = mw <= fm.TEST_MOTORS
OUT = {}


def fit(Ftr, ytr, seed=0):
    sc = StandardScaler().fit(Ftr[ytr == 0])
    lw = LedoitWolf().fit(sc.transform(Ftr[ytr == 0]))
    hgb = HistGradientBoostingClassifier(early_stopping=False, random_state=seed).fit(Ftr, ytr)
    return sc, lw, hgb, lw.mahalanobis(sc.transform(Ftr[ytr == 0])).max()


def score(model, Fx, yx):
    pred, yt = fm.predict(model, Fx)[::P], yx[::P]
    tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
    return dict(f1=round(f1_score(yt, pred), 4), fp=int(fp), fn=int(fn), spec=round(tn / (tn + fp), 4), rec=round(tp / (tp + fn), 4))


def show(name, v):
    OUT[name] = v
    print(name, json.dumps(v, ensure_ascii=False), flush=True)


Ftr, ytr, gtr = F[~te], yw[~te], gw[~te]
base = fit(Ftr, ytr)

# 1. train (in-sample) vs motor CV vs Test: a large train-CV gap means memorising
show('1_train_in_sample', score(base, Ftr, ytr))
show('1_test', score(base, F[te], yw[te]))
assert OUT['1_test']['f1'] == 0.9907, 'does not reproduce the submitted score'
cv = []
for seed in range(5):  # 5 different motor partitions
    order = np.random.RandomState(seed).permutation(np.unique(gtr))
    remap = {g: i for i, g in enumerate(order)}
    gr = np.array([remap[g] for g in gtr])
    pred = np.zeros(len(ytr), bool)
    for a, b in GroupKFold(5).split(Ftr, ytr, gr):
        pred[b] = fm.predict(fit(Ftr[a], ytr[a]), Ftr[b])
    cv.append(round(f1_score(ytr[::P], pred[::P]), 4))
show('1_train_motor_cv_5x5', dict(f1=cv, mean=round(float(np.mean(cv)), 4), std=round(float(np.std(cv)), 4)))

# 2. each rule alone, train vs Test (which rule carries the gap)
sc, lw, hgb, lim = base
for nm, Fx, yx in (('train', Ftr, ytr), ('test', F[te], yw[te])):
    r1 = fm.file_mean(hgb.predict_proba(Fx)[:, 1]) >= 0.5
    r2 = fm.file_mean(lw.mahalanobis(sc.transform(Fx))) > lim
    show(f'2_rules_{nm}', dict(rule1=round(f1_score(yx[::P], r1[::P]), 4), rule2=round(f1_score(yx[::P], r2[::P]), 4)))

# 3. seed stability of the gradient boosting rule
s = [score(fit(Ftr, ytr, k), F[te], yw[te])['f1'] for k in range(10)]
show('3_seeds_test_f1', dict(f1=s, min=min(s), max=max(s)))

# 4. label permutation: motor labels shuffled in Training -> Test F1 must collapse (else leakage)
perm = []
for k in range(5):
    rs = np.random.RandomState(k)
    ug = np.unique(gtr)
    lab = dict(zip(ug, rs.permutation(ug >= 100).astype(int)))
    yp = np.array([lab[g] for g in gtr])
    perm.append(score(fit(Ftr, yp), F[te], yw[te])['f1'])
show('4_label_permutation_test_f1', dict(f1=perm, mean=round(float(np.mean(perm)), 4)))

# 5. learning curve: fewer Training motors per class
lc = {}
for k in (5, 10, 15, 20, 25, 30):
    v = []
    for seed in range(5):
        rs = np.random.RandomState(seed)
        keep = np.concatenate([rs.choice(np.arange(11, 41), k, False), 100 + rs.choice(np.arange(11, 41), k, False)])
        m = np.isin(gtr, keep)
        v.append(score(fit(Ftr[m], ytr[m]), F[te], yw[te])['f1'])
        if k == 30:
            break
    lc[k] = dict(mean=round(float(np.mean(v)), 4), min=min(v), max=max(v))
show('5_learning_curve_test_f1', lc)

# 6. other 30/10 motor splits over all 40 motors: is the official split a lucky one?
#    (diagnostic only; these runs train on official Test motors and are never used to choose anything)
rs_f1, rs_spec, rs_rec = [], [], []
for seed in range(30):
    rs = np.random.RandomState(100 + seed)
    hold = np.concatenate([rs.choice(np.arange(1, 41), 10, False), 100 + rs.choice(np.arange(1, 41), 10, False)])
    h = np.isin(gw, hold)
    r = score(fit(F[~h], yw[~h]), F[h], yw[h])
    rs_f1.append(r['f1']); rs_spec.append(r['spec']); rs_rec.append(r['rec'])
q = lambda a: dict(mean=round(float(np.mean(a)), 4), median=round(float(np.median(a)), 4), min=min(a), p10=round(float(np.percentile(a, 10)), 4), max=max(a))
show('6_random_motor_splits_30', dict(f1=q(rs_f1), spec=q(rs_spec), rec=q(rs_rec), share_ge_0991=round(float(np.mean(np.array(rs_f1) >= 0.9907)), 3),
                                      share_ge_095=round(float(np.mean(np.array(rs_f1) >= 0.95)), 3), all=rs_f1))

# 7. noise robustness on Test (sensor noise as a share of each window's std)
nz = {}
Xte = x[motor <= fm.TEST_MOTORS].reshape(-1, fm.WIN)
for lv in (0.05, 0.1, 0.2):
    rs = np.random.RandomState(0)
    Xn = Xte + rs.normal(0, 1, Xte.shape).astype(np.float32) * Xte.std(1, keepdims=True) * lv
    nz[str(lv)] = score(base, fm.features(Xn), yw[te])
show('7_noise_on_test', nz)

out = Path(__file__).resolve().parent.parent / 'results' / 'report' / 'overfit.json'
out.write_text(json.dumps(OUT, ensure_ascii=False, indent=1), encoding='utf-8')
print('saved', out)
