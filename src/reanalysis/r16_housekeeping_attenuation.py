# -*- coding: utf-8 -*-
"""r16 — 정리정돈 ≤3 신호의 감쇠 추적: 어느 통제 블록이 신호를 흡수하는가"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"; BASE = HERE.parent.parent
REPORT = OUT / "r16_report.txt"; log = []
def P(s=""):
    print(s, flush=True); log.append(str(s)); REPORT.write_text("\n".join(log), encoding="utf-8")

VA = ["안전조직수준", "위원회수준", "인증보유"]
VB_no_hk = ["위험성평가수준", "교육훈련도움", "작업중지권", "작업반장기여"]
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
o["정돈low"] = (o.정리정돈상태 <= 3).astype(int)

dum = {c: pd.get_dummies(o[c], prefix=c, dtype=int).drop(columns=[f"{c}_{b}"], errors="ignore")
       for c, b in BASEL.items()}
reg = pd.get_dummies(o["지역"], prefix="지역", dtype=int).drop(columns=["지역_1"], errors="ignore")
d = pd.concat([o] + list(dum.values()) + [reg], axis=1); d = d.loc[:, ~d.columns.duplicated()]
def z(X): return (X - X.mean()) / X.std(ddof=0)
OFF = np.log(o.종사자수.values); W = o.WT2.values; Y = o.사고건수

def nb(cols):
    X = sm.add_constant(z(d[cols].astype(float)), has_constant="add")
    m = sm.GLM(Y, X, family=sm.families.NegativeBinomial(alpha=1.0),
               offset=OFF, var_weights=W).fit(scale="X2")
    b, se, p = m.params["정돈low"], m.bse["정돈low"], m.pvalues["정돈low"]
    return np.exp(b), np.exp(b-1.96*se), np.exp(b+1.96*se), p

P("=" * 84); P("r16 — 정리정돈 ≤3 신호 감쇠 추적 (음이항+offset+WT2, 재해율 기준)"); P("=" * 84)
lowN = int(o.정돈low.sum()); lowA = int(Y[o.정돈low == 1].sum())
P(f"\n  ≤3점 현장 {lowN}곳 (재해 {lowA}건) vs 4~5점 {len(o)-lowN}곳 (재해 {int(Y.sum())-lowA}건)")
P(f"  원시 재해율: ≤3점 0.876%  vs  4~5점 0.578%   → 1.52배")

steps = [
    ("① 단독 (노출량 offset만)",           ["정돈low"]),
    ("② + 공사규모",                      ["정돈low"] + list(dum["공사규모"].columns)),
    ("③ + 기성공정률",                    ["정돈low"] + list(dum["공사규모"].columns) + list(dum["기성공정률"].columns)),
    ("④ + 공사종류·발주처·외국인",          ["정돈low"] + list(dum["공사규모"].columns) + list(dum["기성공정률"].columns)
                                          + list(dum["공사종류"].columns) + list(dum["발주처"].columns) + ["외국인비율"]),
    ("⑤ + 지역",                         ["정돈low"] + list(dum["공사규모"].columns) + list(dum["기성공정률"].columns)
                                          + list(dum["공사종류"].columns) + list(dum["발주처"].columns) + ["외국인비율"]
                                          + list(reg.columns)),
    ("⑥ + 타 안전관리 변수 (완전 모형)",     ["정돈low"] + list(dum["공사규모"].columns) + list(dum["기성공정률"].columns)
                                          + list(dum["공사종류"].columns) + list(dum["발주처"].columns) + ["외국인비율"]
                                          + list(reg.columns) + VA + VB_no_hk + VM),
]
P(f"\n  {'단계':<28} {'IRR':>7} {'95% CI':>18} {'p':>9}")
prev = None
for nm, cols in steps:
    irr, lo, hi, p = nb(list(dict.fromkeys(cols)))
    st = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "†" if p < .10 else ""
    delta = "" if prev is None else f"  (감쇠 {prev-irr:+.3f})"
    P(f"  {nm:<28} {irr:>7.3f} {f'[{lo:.3f}, {hi:.3f}]':>18} {p:>9.4f}{st}{delta}")
    prev = irr

# 정돈low를 결과로: 어떤 현장이 정돈이 나쁜가
P("\n" + "-" * 84)
P("  뒤집은 질문: 어떤 현장이 정리정돈이 나쁜가 (로지스틱, p<0.05만)")
cols_pred = list(dict.fromkeys(sum([list(v.columns) for v in dum.values()], []) + list(reg.columns)
                               + ["외국인비율", "log종사자수"] + VA + VB_no_hk + VM))
Xg = sm.add_constant(z(d[cols_pred].astype(float)), has_constant="add")
g = sm.Logit(o.정돈low.astype(float), Xg).fit(disp=0, maxiter=300)
for v in sorted([v for v in g.params.index if v != "const" and g.pvalues[v] < 0.05],
                key=lambda v: g.pvalues[v])[:8]:
    P(f"    {v:<18} beta={g.params[v]:+.3f}  p={g.pvalues[v]:.4f}")
P(f"    의사 R² = {1 - g.llf/g.llnull:.3f}")
P("\n✓ 저장: " + str(REPORT))
