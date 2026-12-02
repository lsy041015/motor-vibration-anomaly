"""Figures and numbers for the final report (results/report/). Final model = Desktop IC-PBL_최종모델/final_model.py.
Also records Training-motor CV of the final model (not used for any choice).
Usage: python report_figs.py <folder containing final_model.py>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

sys.path.append(sys.argv[1])
import final_model as M  # noqa: E402

from tune import fault_type_folds, speed_folds  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / 'results' / 'report'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'Malgun Gothic', 'axes.unicode_minus': False, 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 200, 'savefig.bbox': 'tight'})
BLUE, RED, GRAY = '#000000', '#8c8c8c', '#bfbfbf'  # black-and-white print: normal black, abnormal mid gray
FS = 401.9


def main():
    x, yf, mf = M.load()
    X = x.reshape(-1, M.WIN)
    F = M.features(X)
    y, motor = np.repeat(yf, 4), np.repeat(mf, 4)
    te = motor <= 10
    Xtr, Ftr, ytr, gtr = X[~te], F[~te], y[~te], (y * 100 + motor)[~te]
    Fte, yte, gte = F[te], y[te], (y * 100 + motor)[te]
    num = {}

    # ---- final model on Test
    sc, lw, hgb, limit = model = M.fit(Ftr, ytr)
    p, d = M.file_mean(hgb.predict_proba(Fte)[:, 1]), M.file_mean(lw.mahalanobis(sc.transform(Fte)))
    pred = M.predict(model, Fte)
    assert np.array_equal(pred, (p >= 0.5) | (d > limit))
    csv = json.loads((OUT / 'csv_level.json').read_text(encoding='utf-8'))

    def metrics(pr, yy=yte):
        """CSV(file)-level metrics: every model here shares one prediction across a file's 4 windows."""
        pr4 = np.asarray(pr).reshape(-1, 4)
        assert (pr4 == pr4[:, :1]).all(), 'windows of one file disagree'
        pr, yy = pr4[:, 0], yy[::4]
        tn, fp, fn, tp = (int(v) for v in confusion_matrix(yy, pr).ravel())
        return dict(f1=round(f1_score(yy, pr), 4), acc=round((tp + tn) / len(yy), 4), prec=round(tp / max(tp + fp, 1), 4),
                    rec=round(tp / (tp + fn), 4), spec=round(tn / (tn + fp), 4), tn=tn, fp=fp, fn=fn, tp=tp)

    num['final'] = metrics(pred)
    w = csv['final_window_only']  # csv_level.py: each window judged alone, file = 2-of-4 vote
    tn, fp, fn, tp = w['tn'], w['fp'], w['fn'], w['tp']
    num['window_only'] = dict(f1=w['csv_f1'], acc=round((tp + tn) / (tn + fp + fn + tp), 4), prec=round(tp / (tp + fp), 4),
                              rec=round(tp / (tp + fn), 4), spec=round(tn / (tn + fp), 4), tn=tn, fp=fp, fn=fn, tp=tp, window_f1=w['window_f1'])
    num['hgb_only'] = metrics(p >= 0.5)
    num['maha_only'] = metrics(d > limit)
    num['per_motor'] = {f"{'a' if k >= 100 else 'n'}{k % 100}": [round(float(np.mean(v[gte == k] == (k >= 100))), 3)
                                                                 for v in (pred, p >= 0.5, d > limit)] for k in np.unique(gte)}
    num['limit_sens'] = {k: metrics((p >= 0.5) | (d > k * limit))['f1'] for k in (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5)}
    num['prob_sens'] = {k: metrics((p >= k) | (d > limit))['f1'] for k in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)}
    num['n'] = dict(train_files=int((mf > 10).sum()), test_files=int((mf <= 10).sum()), train_win=int((~te).sum()), test_win=int(te.sum()),
                    train_normal=int((ytr == 0).sum()), train_abn=int((ytr == 1).sum()), test_normal=int((yte == 0).sum()), test_abn=int((yte == 1).sum()),
                    train_normal_f=int((ytr == 0).sum()) // 4, train_abn_f=int((ytr == 1).sum()) // 4,
                    test_normal_f=int((yte == 0).sum()) // 4, test_abn_f=int((yte == 1).sum()) // 4)

    # ---- Training-motor CV of the final model (record only)
    def cv(folds):
        o = np.zeros(len(ytr), bool)
        for tr, va in folds:
            o[va] = M.predict(M.fit(Ftr[tr], ytr[tr]), Ftr[va])
        return metrics(o, ytr)
    num['cv'] = cv(list(GroupKFold(5).split(Ftr, ytr, gtr)))
    num['cv_speed'] = cv(speed_folds(Xtr, ytr, gtr)[0])
    num['cv_fault'] = cv(fault_type_folds(Xtr, ytr, gtr)[0])
    num['train'] = metrics(M.predict(model, Ftr), ytr)
    (OUT / 'numbers.json').write_text(json.dumps(num, indent=1, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(num, ensure_ascii=False))

    # ---- fig 1: example signals and mean spectra (Training only)
    t = np.arange(M.WIN) / FS
    f = np.fft.rfftfreq(M.WIN, 1 / FS)
    mag = np.abs(np.fft.rfft(Xtr - Xtr.mean(1, keepdims=True), axis=1)) / M.WIN
    fig, ax = plt.subplots(1, 3, figsize=(11, 2.9), gridspec_kw={'width_ratios': [1, 1, 1.4]})
    for a, lab, c, name in ((ax[0], 0, BLUE, '정상'), (ax[1], 1, RED, '불량')):
        i = np.where(ytr == lab)[0][40]
        a.plot(t, Xtr[i], color=c, lw=0.8)
        a.set(title=f'{name} 윈도우 예 (256 샘플)', xlabel='시간 (s)', ylabel='가속도 (g)')
    for lab, c, name in ((0, BLUE, '정상 평균'), (1, RED, '불량 평균')):
        ax[2].plot(f[1:], mag[ytr == lab].mean(0)[1:], color=c, lw=1.2, ls='--' if lab else '-', label=name)
    ax[2].set(title='Training 평균 스펙트럼', xlabel='주파수 (Hz)', ylabel='FFT 크기')
    ax[2].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / 'fig1_signals.png')

    # ---- fig 2: Test F1 by stage
    # stage 2 code was lost (11-17): its bar is the window-level record, hatched; stages 5/6 already used file mean
    stages = [('2단계*\n지도학습 SVM', 0.635, 'white'), ('3단계\nIsoF+OCSVM', csv['stage3']['csv_f1'], GRAY),
              ('4단계\n속도 특징', csv['stage4']['csv_f1'], GRAY), ('5단계\n주파수 다양화', 0.830, GRAY),
              ('6단계\nMahalanobis', 0.966, GRAY), ('팀원 모델\n결정나무', csv['tree']['csv_f1'], GRAY),
              ('최종\nHistGB OR Maha', num['final']['f1'], 'black')]
    fig, a = plt.subplots(figsize=(8.5, 3.2))
    b = a.bar([s[0] for s in stages], [s[1] for s in stages], color=[s[2] for s in stages], width=0.62,
              edgecolor='black', lw=0.6, hatch=['///'] + [''] * 6)
    a.bar_label(b, fmt='%.3f', padding=2)
    a.axhline(0.9, color='black', ls='--', lw=1)
    a.text(-0.45, 0.905, '목표 0.9', fontsize=9)
    a.set(ylim=(0.5, 1.04), ylabel='Test F1 (CSV 단위)')
    fig.savefig(OUT / 'fig2_stages.png')

    # ---- fig 3: the two scores on Test (file mean)
    fig, a = plt.subplots(figsize=(7, 3.8))
    for lab, c, name in ((0, BLUE, '정상'), (1, RED, '불량')):
        k = yte == lab
        a.scatter(p[k][::4], d[k][::4] / limit, s=18 if lab else 8, alpha=0.75 if lab else 0.35, color='#595959' if lab else c,
                  marker='^' if lab else 'o', label=f'Test {name} 파일', linewidths=0)  # darker, larger triangles: readable in print
    a.axvline(0.5, color='k', ls='--', lw=0.9)
    a.axhline(1.0, color='k', ls='--', lw=0.9)
    a.set(yscale='log', xlabel='HistGradientBoosting 불량 확률 (파일 평균)', ylabel='Mahalanobis 거리 / 정상 최대 거리')
    a.text(0.02, 1.08, '위: 규칙 2로 불량 판정', fontsize=9)
    a.text(0.52, a.get_ylim()[0] * 1.15, '오른쪽: 규칙 1로 불량 판정', fontsize=9)
    a.legend(frameon=False, loc='upper center', markerscale=2.5)
    fig.savefig(OUT / 'fig3_scores.png')

    # ---- fig 4: confusion matrix + per-motor accuracy
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.2), gridspec_kw={'width_ratios': [1, 2.6]})
    m = num['final']
    cm = np.array([[m['tn'], m['fp']], [m['fn'], m['tp']]])
    ax[0].imshow(cm, cmap='Greys')
    for i in range(2):
        for j in range(2):
            ax[0].text(j, i, f'{cm[i, j]:,}', ha='center', va='center', fontsize=13, color='white' if cm[i, j] > 500 else 'black')
    ax[0].set(xticks=[0, 1], yticks=[0, 1], xticklabels=['정상 예측', '불량 예측'], yticklabels=['실제 정상', '실제 불량'], title='혼동행렬 (Test CSV 파일)')
    for s in ax[0].spines.values():
        s.set_visible(False)
    ks = list(num['per_motor'])
    acc = [num['per_motor'][k][0] * 100 for k in ks]
    b = ax[1].bar([('정상 ' if k[0] == 'n' else '불량 ') + k[1:] for k in ks], acc, color=[BLUE if k[0] == 'n' else RED for k in ks], width=0.7)
    ax[1].bar_label(b, fmt='%.0f', fontsize=8, padding=1)
    ax[1].set(ylim=(0, 112), ylabel='정답률 (%)', title='Test 모터별 정답률')
    ax[1].tick_params(axis='x', rotation=60)
    fig.tight_layout()
    fig.savefig(OUT / 'fig4_result.png')

    # ---- fig 5: which rule catches which Test abnormal motor
    ab = [k for k in ks if k[0] == 'a']
    w = 0.27
    fig, a = plt.subplots(figsize=(8.5, 3))
    xs = np.arange(len(ab))
    for j, (name, c) in enumerate((('최종 (OR)', BLUE), ('규칙 1: HistGB만', '#8c8c8c'), ('규칙 2: Mahalanobis만', '#d9d9d9'))):
        a.bar(xs + (j - 1) * w, [num['per_motor'][k][j] * 100 for k in ab], w, label=name, color=c, edgecolor='black', lw=0.6, hatch=['', '', '///'][j])
    a.set(xticks=xs, xticklabels=[f'불량 {k[1:]}' for k in ab], ylabel='검출률 (%)', ylim=(0, 125))
    a.legend(frameon=False, ncol=3, loc='upper center')
    fig.savefig(OUT / 'fig5_rules.png')

    # ---- fig 6: sensitivity
    fig, ax = plt.subplots(1, 2, figsize=(9, 2.9), sharey=True)
    for a, key, xl, cur in ((ax[0], 'limit_sens', 'Mahalanobis 기준 (정상 최대 거리의 배수)', 1.0), (ax[1], 'prob_sens', 'HistGB 확률 기준', 0.5)):
        ks2 = list(num[key])
        a.plot(ks2, [num[key][k] for k in ks2], 'o-', color=BLUE)
        a.axvline(cur, color=GRAY, ls='--', lw=0.9)
        a.axhline(0.9, color='black', ls=':', lw=0.9)
        a.set(xlabel=xl)
    ax[0].set(ylabel='Test F1 (CSV 단위)', ylim=(0.6, 1.01))
    fig.tight_layout()
    fig.savefig(OUT / 'fig6_sens.png')


if __name__ == '__main__':
    main()
