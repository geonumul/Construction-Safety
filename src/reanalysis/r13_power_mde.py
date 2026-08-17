# -*- coding: utf-8 -*-
"""r13 — 귀무 결과의 검정력: 조절효과가 어느 크기였다면 탐지됐을까 (MDE)

'조절효과 없음'을 보고하려면 '탐지 가능했던 최소 효과크기'를 제시해야
리뷰어가 '검정력이 없어서 못 본 것'이라는 반론을 못 편다.

방법: 적합된 주효과 모형에서 상호작용 beta를 인위 주입해 결과를 시뮬레이션,
      각 beta에서 검정 기각률(검정력)을 추정 → 80% 검정력 지점이 MDE.
대상: 인증보유 × 고용노동부감독 (원고의 핵심 조절 가설)
"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"; BASE = HERE.parent.parent
REPORT = OUT / "r13_report.txt"; log = []
def P(s=""):
    print(s, flush=True); log.append(str(s)); REPORT.write_text("\n".join(log), encoding="utf-8")

VA = ["안전조직수준", "위원회수준", "인증보유"]
VB = ["위험성평가수준", "교육훈련도움", "정리정돈상태", "작업중지권", "작업반장기여"]
VM = ["전문지도", "고용노동부감독", "안전보건공단지원"]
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

parts = [pd.get_dummies(o[c], prefix=c, dtype=int).drop(columns=[f"{c}_{b}"], errors="ignore")
         for c, b in BASEL.items()]
parts.append(pd.get_dummies(o["지역"], prefix="지역", dtype=int).drop(columns=["지역_1"], errors="ignore"))
ctrl = pd.concat([o[["외국인비율"]]] + parts, axis=1); ctrl = ctrl.loc[:, ~ctrl.columns.duplicated()]
d = pd.concat([o, ctrl], axis=1); d = d.loc[:, ~d.columns.duplicated()]
def z(X): return (X - X.mean()) / X.std(ddof=0)
COLS = list(ctrl.columns) + VA + VB + VM
OFF = np.log(o.종사자수.values); W = o.WT2.values; Y = o.사고건수.values.astype(float)

KEY = "인증×감독"
d[KEY] = z(d[["인증보유"]].astype(float))["인증보유"] * z(d[["고용노동부감독"]].astype(float))["고용노동부감독"]

Xm = sm.add_constant(z(d[COLS].astype(float)), has_constant="add")
Xi = sm.add_constant(z(d[COLS + [KEY]].astype(float)), has_constant="add")
inter = Xi[KEY].values

# 주효과 모형 적합 → 시뮬레이션 기반
m0 = sm.GLM(Y, Xm, family=sm.families.NegativeBinomial(alpha=1.0), offset=OFF, var_weights=W).fit(scale="X2")
eta0 = (Xm.values @ m0.params.values) + OFF
rng = np.random.default_rng(SEED)
ALPHA_NB = 1.0
NSIM = 300

P("=" * 86); P("r13 — 조절효과 귀무 결과의 검정력 (MDE)"); P("=" * 86)
P(f"\n  대상: 인증보유 × 고용노동부감독")
P(f"  시뮬레이션 {NSIM}회/효과크기, 유의수준 0.05, NB(alpha=1) 생성")
P(f"\n  {'주입 beta':>9} {'상호작용 IRR':>12} {'검정력':>8}")

def simulate(beta_int):
    mu = np.exp(eta0 + beta_int * inter)
    rej = 0
    for _ in range(NSIM):
        lam = rng.gamma(shape=1/ALPHA_NB, scale=mu*ALPHA_NB)   # NB = Gamma-Poisson
        ysim = rng.poisson(lam)
        try:
            ms = sm.GLM(ysim, Xi, family=sm.families.NegativeBinomial(alpha=1.0),
                        offset=OFF, var_weights=W).fit(scale="X2")
            if ms.pvalues[KEY] < 0.05: rej += 1
        except Exception:
            pass
    return rej / NSIM

results = []
for b in [0.00, 0.10, 0.15, 0.20, 0.25, 0.30]:
    pw = simulate(b)
    results.append((b, pw))
    P(f"  {b:>9.2f} {np.exp(b):>12.3f} {pw*100:>7.1f}%")

# MDE 보간
res = np.array(results)
above = res[res[:, 1] >= 0.8]
if len(above):
    lo_idx = np.argmax(res[:, 1] >= 0.8)
    if lo_idx > 0:
        b1, p1 = res[lo_idx-1]; b2, p2 = res[lo_idx]
        mde = b1 + (0.8 - p1) / (p2 - p1) * (b2 - b1)
    else:
        mde = res[0, 0]
    P(f"\n  ★MDE(80% 검정력) ≈ beta {mde:.3f}  →  상호작용 IRR ≈ {np.exp(mde):.3f}")
    P(f"    해석: 상호작용이 재해율을 {np.exp(mde):.2f}배(약 {(np.exp(mde)-1)*100:.0f}%) 이상 바꾸는 크기였다면")
    P(f"          80% 확률로 탐지됐을 것. 그런데 관측된 추정치는 그보다 작고 비유의.")
else:
    P("\n  0.30까지도 80% 미달 — 검정력 부족을 명시해야 함")

P(f"\n  귀무(beta=0)에서 기각률 = {res[0,1]*100:.1f}%  (명목 5%와 비교해 검정 크기 확인)")
P("\n✓ 저장: " + str(REPORT))
