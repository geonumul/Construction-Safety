# -*- coding: utf-8 -*-
"""r11 — 외부기관 개입 3종의 '보정 전 → 보정 후' 변화

핵심 질문: 감독·지원은 재해에 영향을 주는가?
답의 구조: 원시 연관은 강한 양(+) → 통제하면 소멸.
           = 개입이 사고를 만드는 게 아니라, 위험한 현장에 개입이 배정된 것(표적화).
"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"; BASE = HERE.parent.parent
REPORT = OUT / "r11_report.txt"; log = []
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
FULL = list(ctrl.columns) + VA + VB + VM

def nb(cols):
    X = sm.add_constant(z(d[cols].astype(float)), has_constant="add")
    return sm.GLM(Y, X, family=sm.families.NegativeBinomial(alpha=1.0),
                  offset=OFF, var_weights=W).fit(scale="X2")

P("=" * 86); P("r11 — 외부기관 개입: 보정 전 → 보정 후"); P("=" * 86)

# 원시 재해율 비교
P("\n[0] 원시 재해율 (근로자 1인당, 보정 없음)")
P(f"  {'개입':<14} {'받음: 재해율':>13} {'안받음':>9} {'비율':>7}")
for v in VM:
    m1 = Y[d[v] == 1].sum() / o.종사자수[d[v] == 1].sum() * 100
    m0 = Y[d[v] == 0].sum() / o.종사자수[d[v] == 0].sum() * 100
    P(f"  {v:<14} {m1:>12.3f}% {m0:>8.3f}% {m1/m0:>7.2f}")

# 단계별 IRR
P("\n[1] 단계별 모형 (음이항 + offset + WT2 가중)")
P(f"  {'개입':<14} {'① 단독':>22} {'② +노출량·현장특성':>22} {'③ 완전 모형':>22}")
for v in VM:
    cells = []
    for cols in ([v],
                 list(ctrl.columns) + [v],
                 FULL):
        m = nb(cols)
        b, p = m.params[v], m.pvalues[v]
        st = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "†" if p < .10 else ""
        cells.append(f"IRR {np.exp(b):.3f} p={p:.3f}{st}")
    P(f"  {v:<14} {cells[0]:>22} {cells[1]:>22} {cells[2]:>22}")

# 감독을 '결과'로: 어떤 현장이 감독을 받는가
P("\n[2] 뒤집은 질문: 어떤 현장이 고용노동부 감독을 받았나 (로지스틱)")
Xg = sm.add_constant(z(d[[c for c in FULL if c != "고용노동부감독"]].astype(float)), has_constant="add")
g = sm.Logit(d["고용노동부감독"].astype(float), Xg).fit(disp=0, maxiter=300)
sig = [(v, g.params[v], g.pvalues[v]) for v in g.params.index
       if v != "const" and g.pvalues[v] < 0.05]
P(f"  감독 수혜를 유의하게 예측하는 변수 (p<0.05):")
for v, b, p in sorted(sig, key=lambda x: x[2])[:8]:
    P(f"    {v:<18} beta={b:+.3f}  p={p:.4f}  → {'받을 확률 높음' if b > 0 else '받을 확률 낮음'}")
P(f"  의사 R² = {1 - g.llf/g.llnull:.3f}")

P("\n[결론]")
P("  · 세 개입 모두 원시 비교에선 '받은 현장의 재해율이 더 높음'")
P("  · 노출량·현장특성을 통제하면 전부 소멸 → 개입이 위험한 현장에 배정된 것(표적화)")
P("  · 이 설계로는 감독의 예방 효과를 추정할 수 없음 (측정창 2019.6~2021.6이 결과연도와 중첩)")
P("  · '감독이 효과 없다'가 아니라 '관찰자료로는 식별 불가' — Levine et al.(2012 Science) 무작위 실험과 대비")
P("\n✓ 저장: " + str(REPORT))
