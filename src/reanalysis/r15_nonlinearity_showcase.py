# -*- coding: utf-8 -*-
"""r15 — 'LR이 놓치고 ML이 잡은' 비선형 사례의 파라메트릭 확정

ALE(r08)가 보여준 두 모양:
  · 위험성평가: 0(-) 1(+) 2(-)  ← 역U자. 선형 코딩(0,1,2)으로는 절대 안 보임
  · 정리정돈:   3점과 4점 사이 부호 전환  ← 계단형. 선형 기울기로는 희석됨

절차: 선형 코딩 vs 범주형 더미를 같은 모형에서 비교 + 우도비 검정.
ML이 찾은 모양이 회귀에서 확정되면 → 'XAI 유도 모형 재설정(XAI-guided specification)' 사례.
"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"; BASE = HERE.parent.parent
REPORT = OUT / "r15_report.txt"; log = []
def P(s=""):
    print(s, flush=True); log.append(str(s)); REPORT.write_text("\n".join(log), encoding="utf-8")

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
ctrl = pd.concat([o[["외국인비율"]]] + parts, axis=1); ctrl = ctrl.loc[:, ~ctrl.columns.duplicated()]
d = pd.concat([o, ctrl], axis=1); d = d.loc[:, ~d.columns.duplicated()]
def z(X): return (X - X.mean()) / X.std(ddof=0)
OFF = np.log(o.종사자수.values); W = o.WT2.values; Y = o.사고건수

def nb(cols, dd=None):
    dd = d if dd is None else dd
    X = sm.add_constant(z(dd[cols].astype(float)), has_constant="add")
    return sm.GLM(Y, X, family=sm.families.NegativeBinomial(alpha=1.0),
                  offset=OFF, var_weights=W).fit(scale="X2")

BASECOLS = list(ctrl.columns) + VA + [v for v in VB] + VM

P("=" * 86); P("r15 — 비선형 사례의 파라메트릭 확정 (XAI 유도 모형 재설정)"); P("=" * 86)

# ══════════════ (1) 위험성평가: 선형 vs 범주형 ══════════════
P("\n" + "=" * 86); P("[1] 위험성평가수준 — ALE가 보여준 역U자(0:− 1:+ 2:−)를 회귀로 검정"); P("=" * 86)
P(f"\n  분포: 0=미실시 {int((o.위험성평가수준==0).sum())} / 1=비정기 실시 {int((o.위험성평가수준==1).sum())} / "
  f"2=정기+참여 {int((o.위험성평가수준==2).sum())}")

m_lin = nb(BASECOLS)
P(f"\n  ① 선형 코딩(0,1,2 그대로) — 원논문 방식")
P(f"     beta={m_lin.params['위험성평가수준']:+.4f}  p={m_lin.pvalues['위험성평가수준']:.4f}   → 아무것도 안 보임")

d2 = d.copy()
d2["위평_미실시"] = (o.위험성평가수준 == 0).astype(int)
d2["위평_비정기"] = (o.위험성평가수준 == 1).astype(int)
cols_cat = [c for c in BASECOLS if c != "위험성평가수준"] + ["위평_미실시", "위평_비정기"]
m_cat = nb(cols_cat, d2)
P(f"\n  ② 범주형 더미 (기준 = 정기실시+근로자참여)")
for v, nm in [("위평_미실시", "미실시 vs 정기"), ("위평_비정기", "비정기 실시 vs 정기")]:
    b, se, p = m_cat.params[v], m_cat.bse[v], m_cat.pvalues[v]
    st = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "†" if p < .10 else ""
    P(f"     {nm:<22} IRR {np.exp(b):.3f} [{np.exp(b-1.96*se):.3f}, {np.exp(b+1.96*se):.3f}]  p={p:.4f}{st}")

lr_stat = 2 * (m_cat.llf - m_lin.llf); lr_p = stats.chi2.sf(lr_stat, 1)
P(f"\n  ③ 우도비 검정 (선형 vs 범주형): chi2={lr_stat:.3f}, df=1, p={lr_p:.4f}")
P(f"     → {'★범주형이 유의하게 낫다 = 비선형 모양이 실재' if lr_p < .05 else '개선 근거 약함'}")

# ══════════════ (2) 정리정돈: 선형 vs 계단형 ══════════════
P("\n" + "=" * 86); P("[2] 정리정돈상태 — ALE가 보여준 3↔4 계단을 회귀로 검정"); P("=" * 86)
P(f"\n  분포: " + " / ".join(f"{k}점 {int(v)}" for k, v in o.정리정돈상태.value_counts().sort_index().items()))

P(f"\n  ① 선형 코딩(1~5 그대로)")
P(f"     beta={m_lin.params['정리정돈상태']:+.4f}  p={m_lin.pvalues['정리정돈상태']:.4f}")

d3 = d.copy()
d3["정돈_3이하"] = (o.정리정돈상태 <= 3).astype(int)
d3["정돈_4"] = (o.정리정돈상태 == 4).astype(int)   # 기준 = 5점
cols_st = [c for c in BASECOLS if c != "정리정돈상태"] + ["정돈_3이하", "정돈_4"]
m_st = nb(cols_st, d3)
P(f"\n  ② 범주형 (기준 = 5점)")
for v, nm in [("정돈_3이하", "3점 이하 vs 5점"), ("정돈_4", "4점 vs 5점")]:
    b, se, p = m_st.params[v], m_st.bse[v], m_st.pvalues[v]
    st = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "†" if p < .10 else ""
    P(f"     {nm:<22} IRR {np.exp(b):.3f} [{np.exp(b-1.96*se):.3f}, {np.exp(b+1.96*se):.3f}]  p={p:.4f}{st}")

lr2 = 2 * (m_st.llf - m_lin.llf); lr2_p = stats.chi2.sf(lr2, 1)
P(f"\n  ③ 우도비 검정: chi2={lr2:.3f}, df=1, p={lr2_p:.4f}")

# ══════════════ (3) 원시 재해율로 직관 확인 ══════════════
P("\n" + "=" * 86); P("[3] 원시 재해율 (근로자 1인당) — 눈으로 확인"); P("=" * 86)
P("\n  위험성평가:")
for k, nm in [(0, "미실시"), (1, "비정기 실시"), (2, "정기+참여")]:
    m = (o.위험성평가수준 == k)
    P(f"    {nm:<10} n={int(m.sum()):>5}  재해율 {Y[m].sum()/o.종사자수[m].sum()*100:.3f}%")
P("\n  정리정돈:")
for k in (3, 4, 5):
    m = (o.정리정돈상태 <= 3) if k == 3 else (o.정리정돈상태 == k)
    nm = "≤3점" if k == 3 else f"{k}점"
    P(f"    {nm:<10} n={int(m.sum()):>5}  재해율 {Y[m].sum()/o.종사자수[m].sum()*100:.3f}%")

P("\n✓ 저장: " + str(REPORT))
