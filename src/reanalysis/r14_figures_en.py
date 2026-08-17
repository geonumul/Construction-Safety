# -*- coding: utf-8 -*-
"""r14 — 투고용 영문 그림 4종 (300dpi PNG)
fig1 사양 곡선 / fig2 SHAP 중요도+부트스트랩CI / fig3 ALE 패널 / fig4 포착률 곡선
"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightgbm as lgb, shap
import statsmodels.api as sm
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"; BASE = HERE.parent.parent
FIG = OUT / "figures_en"; FIG.mkdir(exist_ok=True)
SEED = 42
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

EN = {"안전조직수준": "Safety organization", "위원회수준": "OSH committee",
      "인증보유": "OHSMS certification", "위험성평가수준": "Risk assessment (paperwork)",
      "교육훈련도움": "Safety training", "정리정돈상태": "Housekeeping",
      "작업중지권": "Right to stop work", "작업반장기여": "Foreman engagement",
      "전문지도": "Expert guidance", "고용노동부감독": "MOEL inspection",
      "안전보건공단지원": "KOSHA support", "외국인비율": "% foreign workers"}
VA = ["안전조직수준", "위원회수준", "인증보유"]
VB = ["위험성평가수준", "교육훈련도움", "정리정돈상태", "작업중지권", "작업반장기여"]
VM = ["전문지도", "고용노동부감독", "안전보건공단지원"]
BASEL = {"공사규모": 2, "발주처": 2, "기성공정률": 3, "공사종류": 7}

raw = pd.read_csv(BASE / "data" / "raw_2021.csv", encoding="cp949", low_memory=False)
o = pd.read_csv(OUT / "reanalysis_data.csv", encoding="utf-8-sig")
r = raw.loc[~(raw.Q27_3_1.isna() & raw.Q27_3_2.isna() & raw.Q27_3_3.isna())]
r = r.loc[r.Q27_3_3 != 30]; r = r.loc[r.Q6 != 9]
r = r.loc[~(r.Q10.isin([4, 9]) | (r.Q10_1 == 9))]
r = r.loc[r.Q14.notna()]; r = r.loc[r.Q9 != 9]
r = r.loc[~(r[["Q4_1", "Q4_2", "Q4_3", "Q4_4"]] == 99999).any(axis=1)].reset_index(drop=True)
o = o.copy()
o["사고건수"] = (r.Q27_3_1.fillna(0) + r.Q27_3_2.fillna(0) + r.Q27_3_3.fillna(0)).values
o["WT2"] = pd.to_numeric(r.WT2, errors="coerce").values

parts = [pd.get_dummies(o[c], prefix=c, dtype=int).drop(columns=[f"{c}_{b}"], errors="ignore")
         for c, b in BASEL.items()]
parts.append(pd.get_dummies(o["지역"], prefix="지역", dtype=int).drop(columns=["지역_1"], errors="ignore"))
X = pd.concat([o[["외국인비율"] + VA + VB + VM]] + parts, axis=1); X = X.loc[:, ~X.columns.duplicated()]
y = o.사고건수.values.astype(float); N = o.종사자수.values.astype(float); W = o.WT2.values
BR = y.sum() / N.sum(); INIT = np.log(N * BR)
PARAMS = dict(objective="poisson", n_estimators=400, learning_rate=0.05, num_leaves=15,
              min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
              reg_lambda=1.0, random_state=SEED, verbose=-1)
def fit(yy, Xd=None, init=None, w=None):
    m = lgb.LGBMRegressor(**PARAMS)
    m.fit(X if Xd is None else Xd, yy, init_score=INIT if init is None else init,
          sample_weight=W if w is None else w)
    return m

# ── fig1 사양 곡선 ──
sc = pd.read_csv(OUT / "t6_spec_curve.csv", encoding="utf-8-sig")
cnt = sc[sc.모형.str.startswith("count")].sort_values("IRR").reset_index(drop=True)
fig, ax = plt.subplots(figsize=(6.5, 3.2))
colors = ["#1a6faf" if p < .05 else "#7fb3d8" if p < .10 else "#c4c4c4" for p in cnt.p]
ax.scatter(range(len(cnt)), cnt.IRR, c=colors, s=22, zorder=3)
ax.axhline(1.0, color="0.3", lw=0.8, ls="--")
ax.axhline(cnt.IRR.median(), color="#1a6faf", lw=0.8, ls=":", alpha=.6)
ax.set_xlabel("Model specification (sorted)"); ax.set_ylabel("IRR: OHSMS certification")
ax.set_title("Specification curve — 32 count-model specifications", fontsize=10)
ax.text(0.02, 0.06, "dark: p<0.05 (25/32)   light: p<0.10   grey: p≥0.10\nmedian IRR = 0.841 · protective in 32/32",
        transform=ax.transAxes, fontsize=7.5, va="bottom")
fig.tight_layout(); fig.savefig(FIG / "fig1_spec_curve.png", dpi=300); plt.close(fig)
print("fig1 저장")

# ── fig2 SHAP 중요도 + 부트스트랩 CI ──
model = fit(y)
imp0 = np.abs(shap.TreeExplainer(model).shap_values(X)).mean(0)
NB = 150; rng = np.random.default_rng(SEED); boot = np.zeros((NB, X.shape[1]))
idx = np.arange(len(y))
for b in range(NB):
    s = rng.choice(idx, len(idx), replace=True)
    mb = fit(y[s], X.iloc[s], INIT[s], W[s])
    boot[b] = np.abs(shap.TreeExplainer(mb).shap_values(X.iloc[s])).mean(0)
keep = [X.columns.get_loc(c) for c in VA + VB + VM]
names = [EN[X.columns[j]] for j in keep]
vals = imp0[keep]; lo = np.percentile(boot, 2.5, 0)[keep]; hi = np.percentile(boot, 97.5, 0)[keep]
order = np.argsort(vals)
fig, ax = plt.subplots(figsize=(5.6, 3.6))
cols = ["#b6482f" if "certification" in names[j] else
        "#c9873b" if "paperwork" in names[j] else "#4878a8" for j in order]
ax.barh(range(len(order)), vals[order], xerr=[vals[order]-lo[order], hi[order]-vals[order]],
        color=cols, error_kw=dict(lw=0.9, capsize=2), height=0.62)
ax.set_yticks(range(len(order))); ax.set_yticklabels([names[j] for j in order], fontsize=8)
ax.set_xlabel("mean |SHAP| (log incident-rate scale)")
ax.set_title("SHAP importance of safety-management variables\n(Poisson GBM with exposure offset; bootstrap 95% CI)", fontsize=9.5)
fig.tight_layout(); fig.savefig(FIG / "fig2_shap_importance.png", dpi=300); plt.close(fig)
print("fig2 저장")

# ── fig3 ALE 패널 (부트스트랩 밴드) ──
def ale_curve(m, Xd, col, grid):
    x = Xd[col].values; eff = []
    for i in range(len(grid) - 1):
        msk = (x >= grid[i]) & (x <= grid[i+1]) if i == len(grid)-2 else (x >= grid[i]) & (x < grid[i+1])
        if msk.sum() == 0: eff.append(0.0); continue
        Xl = Xd[msk].copy(); Xu = Xd[msk].copy()
        Xl[col] = grid[i]; Xu[col] = grid[i+1]
        eff.append(np.mean(m.predict(Xu, raw_score=True) - m.predict(Xl, raw_score=True)))
    cum = np.concatenate([[0], np.cumsum(eff)]); return cum - cum.mean()

targets = [("정리정돈상태", np.array([1., 3., 4., 5.]), "Housekeeping (1–5)"),
           ("인증보유", np.array([0., 1.]), "OHSMS certification (0/1)"),
           ("위험성평가수준", np.array([0., 1., 2.]), "Risk-assessment paperwork (0–2)")]
NBA = 100; curves = {t[0]: [] for t in targets}
for b in range(NBA):
    s = rng.choice(idx, len(idx), replace=True)
    mb = fit(y[s], X.iloc[s], INIT[s], W[s])
    for col, grid, _ in targets:
        curves[col].append(ale_curve(mb, X.iloc[s], col, grid))
fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.7), sharey=True)
for ax, (col, grid, ttl) in zip(axes, targets):
    C = np.array(curves[col])
    med = np.median(C, 0); lo_ = np.percentile(C, 2.5, 0); hi_ = np.percentile(C, 97.5, 0)
    ax.fill_between(grid, lo_, hi_, alpha=.25, color="#4878a8", lw=0)
    ax.plot(grid, med, "-o", color="#1a4f7a", ms=4)
    ax.axhline(0, color="0.4", lw=0.7, ls="--")
    ax.set_title(ttl, fontsize=8.5); ax.set_xticks(grid)
axes[0].set_ylabel("ALE (log incident rate)")
fig.suptitle("Accumulated local effects with bootstrap 95% bands", fontsize=10, y=1.02)
fig.tight_layout(); fig.savefig(FIG / "fig3_ale_panel.png", dpi=300, bbox_inches="tight"); plt.close(fig)
print("fig3 저장")

# ── fig4 포착률 곡선 ──
yb = o.accident.values
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
oof = np.zeros(len(yb))
for tr, te in cv.split(X, yb):
    rf = RandomForestClassifier(n_estimators=500, max_depth=8, min_samples_leaf=10,
                                random_state=SEED, n_jobs=-1).fit(X.iloc[tr], yb[tr])
    oof[te] = rf.predict_proba(X.iloc[te])[:, 1]
ordr = np.argsort(-oof)
frac = np.arange(1, len(yb)+1) / len(yb)
capture = np.cumsum(yb[ordr]) / yb.sum()
fig, ax = plt.subplots(figsize=(4.6, 3.4))
ax.plot(frac*100, capture*100, color="#1a4f7a", lw=1.6, label="Model-ranked inspection")
ax.plot([0, 100], [0, 100], color="0.5", lw=0.9, ls="--", label="Random inspection")
ax.axvline(26.4, color="#b6482f", lw=0.8, ls=":")
ax.annotate("50% of accident sites\nfound at 26% inspected", xy=(26.4, 50), xytext=(40, 32),
            fontsize=7.5, arrowprops=dict(arrowstyle="->", lw=0.7))
ax.set_xlabel("% of sites inspected (ranked by predicted risk)")
ax.set_ylabel("% of accident sites captured")
ax.set_title("Inspection-targeting value of the model", fontsize=10)
ax.legend(fontsize=7.5, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "fig4_capture_curve.png", dpi=300); plt.close(fig)
print("fig4 저장")
print("\n✓ 전체 저장:", FIG)
