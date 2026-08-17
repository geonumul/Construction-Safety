# -*- coding: utf-8 -*-
"""r17 — 안전관리 변수 11개 전수 판정 (변수 분류 체계)

각 변수에 대해:
  ① 단독 (노출량 offset만)          — 원시 연관
  ② + 현장특성 (규모·공정·공종·발주처·외국인·지역) — 현장 조건 보정
  ③ 완전 모형 (다른 안전관리 변수까지)  — 독립 기여
  ④ ML(재해율 GBM) ALE 모양          — 척도 내부 어디서 움직이나
  ⑤ 다른 변수로 얼마나 설명되나        — 대리지표 정도

판정: 독립연관 / 대리지표 / 무관 / 식별불가(표적화) / 분산없음
"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
import lightgbm as lgb

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"; BASE = HERE.parent.parent
REPORT = OUT / "r17_report.txt"; log = []
def P(s=""):
    print(s, flush=True); log.append(str(s)); REPORT.write_text("\n".join(log), encoding="utf-8")

VA = ["안전조직수준", "위원회수준", "인증보유"]
VB = ["위험성평가수준", "교육훈련도움", "정리정돈상태", "작업중지권", "작업반장기여"]
VM = ["전문지도", "고용노동부감독", "안전보건공단지원"]
ALLV = VA + VB + VM
LIKERT = ["교육훈련도움", "정리정돈상태", "작업중지권", "작업반장기여"]
BASEL = {"공사규모": 2, "발주처": 2, "기성공정률": 3, "공사종류": 7}
SEED = 42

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

dum = {c: pd.get_dummies(o[c], prefix=c, dtype=int).drop(columns=[f"{c}_{b}"], errors="ignore")
       for c, b in BASEL.items()}
reg = pd.get_dummies(o["지역"], prefix="지역", dtype=int).drop(columns=["지역_1"], errors="ignore")
d = pd.concat([o] + list(dum.values()) + [reg], axis=1); d = d.loc[:, ~d.columns.duplicated()]
SITE = sum([list(v.columns) for v in dum.values()], []) + list(reg.columns) + ["외국인비율"]
def z(X): return (X - X.mean()) / X.std(ddof=0)
OFF = np.log(o.종사자수.values); W = o.WT2.values; Y = o.사고건수

def nb_one(cols, target):
    X = sm.add_constant(z(d[list(dict.fromkeys(cols))].astype(float)), has_constant="add")
    m = sm.GLM(Y, X, family=sm.families.NegativeBinomial(alpha=1.0),
               offset=OFF, var_weights=W).fit(scale="X2")
    return np.exp(m.params[target]), m.pvalues[target]

# GBM + ALE
X_gbm = pd.concat([o[["외국인비율"] + ALLV]] + list(dum.values()) + [reg], axis=1)
X_gbm = X_gbm.loc[:, ~X_gbm.columns.duplicated()]
BR = Y.sum() / o.종사자수.sum(); INIT = np.log(o.종사자수.values * BR)
gbm = lgb.LGBMRegressor(objective="poisson", n_estimators=400, learning_rate=0.05,
                        num_leaves=15, min_child_samples=20, subsample=0.8, subsample_freq=1,
                        colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, verbose=-1)
gbm.fit(X_gbm, Y, init_score=INIT, sample_weight=W)

def ale(col, grid):
    x = X_gbm[col].values; eff = []
    for i in range(len(grid) - 1):
        m = (x >= grid[i]) & (x <= grid[i+1]) if i == len(grid)-2 else (x >= grid[i]) & (x < grid[i+1])
        if m.sum() == 0: eff.append(0.0); continue
        Xl = X_gbm[m].copy(); Xu = X_gbm[m].copy(); Xl[col] = grid[i]; Xu[col] = grid[i+1]
        eff.append(np.mean(gbm.predict(Xu, raw_score=True) - gbm.predict(Xl, raw_score=True)))
    cum = np.concatenate([[0], np.cumsum(eff)]); return cum - cum.mean()

def predictability(v):
    others = [x for x in ALLV if x != v] + SITE + ["log종사자수"]
    Xp = sm.add_constant(z(d[list(dict.fromkeys(others))].astype(float)), has_constant="add")
    yv = d[v].astype(float)
    if yv.nunique() <= 2:
        try:
            g = sm.Logit((yv > yv.min()).astype(float), Xp).fit(disp=0, maxiter=200)
            return 1 - g.llf / g.llnull
        except Exception:
            return np.nan
    m = sm.OLS(yv, Xp).fit()
    return m.rsquared

P("=" * 96); P("r17 — 안전관리 변수 11개 전수 판정"); P("=" * 96)
P(f"\n{'변수':<12} {'①단독':>16} {'②+현장특성':>16} {'③완전모형':>16} {'④ML절단점(≤3더미)':>18} {'⑤설명도':>7}")
rows = []
for v in ALLV:
    var = d[v].astype(float)
    if var.std() == 0 or var.nunique() < 2 or min(var.value_counts()) < 5:
        note = f"분산 부족 (분포 {dict(var.value_counts().astype(int))})"
    a = nb_one([v], v)
    b = nb_one([v] + SITE, v)
    c = nb_one([v] + SITE + [x for x in ALLV if x != v], v)
    cut = ("", "")
    if v in LIKERT:
        d["_cut"] = (d[v] <= 3).astype(int)
        if d["_cut"].std() > 0:
            cut = nb_one(["_cut"] + SITE, "_cut")
    def f(t):
        irr, p = t
        st = "**" if p < .01 else "*" if p < .05 else "†" if p < .10 else ""
        return f"{irr:.3f} p={p:.3f}{st}"
    pr = predictability(v)
    cuttxt = f(cut) if cut != ("", "") else "-"
    P(f"{v:<12} {f(a):>16} {f(b):>16} {f(c):>16} {cuttxt:>18} {pr:>7.2f}")
    rows.append((v, a, b, c, cut, pr))

# ALE 모양
P("\n" + "=" * 96); P("④ ALE 모양 (재해율 GBM, 로그척도, 평균 0 중심)"); P("=" * 96)
for v in ALLV:
    vals = sorted(d[v].unique())
    grid = np.array(vals, dtype=float)
    if len(grid) < 2:
        P(f"\n  {v}: 값이 하나뿐"); continue
    c_ = ale(v, grid)
    flips = [f"{grid[i]:.0f}→{grid[i+1]:.0f}" for i in range(len(c_)-1)
             if np.sign(c_[i]) != np.sign(c_[i+1]) and abs(c_[i+1]-c_[i]) > 0.01]
    shape = " ".join(f"{g:.0f}:{e:+.3f}" for g, e in zip(grid, c_))
    P(f"  {v:<12} {shape}"
      + (f"   ◀부호전환 {','.join(flips)}" if flips else ""))

# 종합 판정
P("\n" + "=" * 96); P("■ 종합 판정"); P("=" * 96)
P(f"\n{'변수':<12} {'판정':<14} {'근거'}")
for v, a, b, c, cut, pr in rows:
    dist = d[v].value_counts()
    if d[v].std() == 0 or (dist.min() / len(d) < 0.03 and d[v].nunique() == 2):
        verdict, why = "분산없음", f"소수범주 {int(dist.min())}곳뿐 — 검정 자체가 불가"
    elif c[1] < 0.05:
        verdict, why = "★독립연관", f"완전 보정 후에도 유의 (p={c[1]:.3f})"
    elif v in VM and a[1] < 0.05:
        verdict, why = "식별불가", "원시 연관은 표적화로 설명 — 관찰자료로 효과 추정 불가"
    elif (a[1] < 0.05 or (cut != ("", "") and cut[1] < 0.05)) and pr > 0.25:
        verdict, why = "대리지표", f"원시/절단 연관 있으나 타 변수로 설명됨 (설명도 {pr:.2f})"
    elif a[1] < 0.05:
        verdict, why = "약한연관", f"단독 p={a[1]:.3f}, 보정 후 소멸"
    else:
        verdict, why = "무관", f"단독에서도 비유의 (p={a[1]:.3f})"
    P(f"{v:<12} {verdict:<14} {why}")

P("\n✓ 저장: " + str(REPORT))
