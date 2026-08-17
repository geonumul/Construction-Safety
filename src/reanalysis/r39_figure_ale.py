# -*- coding: utf-8 -*-
"""누적국소효과(ALE) 패널을 Safety Science 게재본 스타일로 다시 그린다.
계산은 r14_figures_en.py와 같다. 스타일만 바꾼다.
"""
import sys, io, os, warnings
sys.path = [p for p in sys.path if 'scratchpad' not in p.replace('\\', '/')]
warnings.filterwarnings('ignore')
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import lightgbm as lgb

SEED = 42
BASE = Path('repo')
OUT = BASE / 'src' / 'reanalysis' / 'outputs'
FIG = Path('newfigs'); FIG.mkdir(exist_ok=True)

VA = ['안전조직수준', '위원회수준', '인증보유']
VB = ['위험성평가수준', '교육훈련도움', '정리정돈상태', '작업중지권', '작업반장기여']
VM = ['전문지도', '고용노동부감독', '안전보건공단지원']
BASEL = {'공사규모': 2, '발주처': 2, '기성공정률': 3, '공사종류': 7}

raw = pd.read_csv(BASE / 'data' / 'raw_2021.csv', encoding='cp949', low_memory=False)
o = pd.read_csv(OUT / 'reanalysis_data.csv', encoding='utf-8-sig')
r = raw.loc[~(raw.Q27_3_1.isna() & raw.Q27_3_2.isna() & raw.Q27_3_3.isna())]
r = r.loc[r.Q27_3_3 != 30]; r = r.loc[r.Q6 != 9]
r = r.loc[~(r.Q10.isin([4, 9]) | (r.Q10_1 == 9))]
r = r.loc[r.Q14.notna()]; r = r.loc[r.Q9 != 9]
r = r.loc[~(r[['Q4_1', 'Q4_2', 'Q4_3', 'Q4_4']] == 99999).any(axis=1)].reset_index(drop=True)
assert len(r) == len(o) == 1372, (len(r), len(o))
o = o.copy()
o['사고건수'] = (r.Q27_3_1.fillna(0) + r.Q27_3_2.fillna(0) + r.Q27_3_3.fillna(0)).values
o['WT2'] = pd.to_numeric(r.WT2, errors='coerce').values
print('표본 %d · 사고 %d · WT2 결측 %d' % (len(o), int(o.사고건수.sum()), int(o.WT2.isna().sum())))

parts = [pd.get_dummies(o[c], prefix=c, dtype=int).drop(columns=['%s_%s' % (c, b)], errors='ignore')
         for c, b in BASEL.items()]
parts.append(pd.get_dummies(o['지역'], prefix='지역', dtype=int).drop(columns=['지역_1'], errors='ignore'))
X = pd.concat([o[['외국인비율'] + VA + VB + VM]] + parts, axis=1)
X = X.loc[:, ~X.columns.duplicated()]
y = o.사고건수.values.astype(float); N = o.종사자수.values.astype(float); W = o.WT2.values
BR = y.sum() / N.sum(); INIT = np.log(N * BR)
PARAMS = dict(objective='poisson', n_estimators=400, learning_rate=0.05, num_leaves=15,
              min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
              reg_lambda=1.0, random_state=SEED, verbose=-1)

def fit(yy, Xd, init, w):
    m = lgb.LGBMRegressor(**PARAMS)
    m.fit(Xd, yy, sample_weight=w, init_score=init)
    return m

def ale_curve(m, Xd, col, grid):
    x = Xd[col].values; eff = []
    for i in range(len(grid) - 1):
        msk = (x >= grid[i]) & (x <= grid[i + 1]) if i == len(grid) - 2 else (x >= grid[i]) & (x < grid[i + 1])
        if msk.sum() == 0:
            eff.append(0.0); continue
        Xl = Xd[msk].copy(); Xu = Xd[msk].copy()
        Xl[col] = grid[i]; Xu[col] = grid[i + 1]
        eff.append(np.mean(m.predict(Xu, raw_score=True) - m.predict(Xl, raw_score=True)))
    cum = np.concatenate([[0], np.cumsum(eff)])
    return cum - cum.mean()

targets = [('정리정돈상태', np.array([1., 3., 4., 5.]), 'Housekeeping (1 to 5)'),
           ('인증보유', np.array([0., 1.]), 'OHSMS certification'),
           ('위험성평가수준', np.array([0., 1., 2.]), 'Risk-assessment documentation')]
rng = np.random.default_rng(SEED)
idx = np.arange(len(o))
NB = 100
curves = {t[0]: [] for t in targets}
for b in range(NB):
    s = rng.choice(idx, len(idx), replace=True)
    mb = fit(y[s], X.iloc[s], INIT[s], W[s])
    for col, grid, _ in targets:
        curves[col].append(ale_curve(mb, X.iloc[s], col, grid))
    if (b + 1) % 25 == 0:
        print('  부트스트랩 %d/%d' % (b + 1, NB), flush=True)

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman'],
    'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'axes.linewidth': 0.8, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
    'xtick.major.size': 3, 'ytick.major.size': 3,
    'axes.spines.top': False, 'axes.spines.right': False,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})
fig, axes = plt.subplots(1, 3, figsize=(7.48, 2.5), sharey=True)
for ax, (col, grid, ttl) in zip(axes, targets):
    C = np.array(curves[col])
    med = np.median(C, 0); lo = np.percentile(C, 2.5, 0); hi = np.percentile(C, 97.5, 0)
    ax.fill_between(grid, lo, hi, color='0.85', lw=0, zorder=1)
    ax.plot(grid, med, '-', color='black', lw=1.0, zorder=3)
    ax.plot(grid, med, 'o', ms=3.6, mfc='black', mec='black', mew=0.8, zorder=4)
    ax.axhline(0, color='0.45', lw=0.8, ls='--', zorder=2)
    ax.set_title(ttl, fontsize=9, pad=6)
    ax.set_xticks(grid)
    ax.set_xlabel('Rating' if col == '정리정돈상태' else ('Level' if col == '위험성평가수준' else 'Held'))
    print('%-14s ALE %s' % (col, np.round(med, 3)))
axes[0].set_ylabel('Accumulated local effect\n(log injury rate)')
fig.subplots_adjust(left=0.105, right=0.985, top=0.88, bottom=0.20, wspace=0.13)
fig.savefig(FIG / 'fig5_ale_panel.pdf')
fig.savefig(FIG / 'fig5_ale_panel.png', dpi=600)
plt.close(fig)
print('\n저장: fig5_ale_panel (PDF + 600dpi PNG)')
