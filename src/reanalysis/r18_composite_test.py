# -*- coding: utf-8 -*-
"""r18 — 원논문 2.2/2.3의 '통합척도' 논리 검정 + ML이 찾은 변수별 절단점

발견: 리커트 4개가 개별로는 전부 경계선(p 0.07~0.10)이고 서로 상관 높음(설명도 0.42~0.46)
    → 원논문이 이론에서 주장한 대로 '하나의 구성개념'이라면, 묶으면 유의할 수 있다.

(1) 현장 안전행동 통합지수 (리커트 4개 평균 z) — 사다리 검정
(2) 내부체계 통합지수 (조직+위원회+인증) — 사다리 + 인증 분리 기여
(3) ML이 찾은 변수별 절단점 재검정 (작업반장은 2→3에서 꺾임 → ≤2 더미)
"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"; BASE = HERE.parent.parent
REPORT = OUT / "r18_report.txt"; log = []
def P(s=""):
    print(s, flush=True); log.append(str(s)); REPORT.write_text("\n".join(log), encoding="utf-8")

VA = ["안전조직수준", "위원회수준", "인증보유"]
VB = ["위험성평가수준", "교육훈련도움", "정리정돈상태", "작업중지권", "작업반장기여"]
VM = ["전문지도", "고용노동부감독", "안전보건공단지원"]
LIK4 = ["교육훈련도움", "정리정돈상태", "작업중지권", "작업반장기여"]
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
    b, se, p = m.params[target], m.bse[target], m.pvalues[target]
    return np.exp(b), np.exp(b-1.96*se), np.exp(b+1.96*se), p

def show(t, nm):
    irr, lo, hi, p = t
    st = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "†" if p < .10 else ""
    P(f"    {nm:<34} IRR {irr:.3f} [{lo:.3f}, {hi:.3f}]  p={p:.4f}{st}")

# Cronbach's alpha
def cronbach(items):
    Xi = d[items].astype(float)
    k = len(items)
    return k/(k-1) * (1 - Xi.var(ddof=1).sum()/Xi.sum(axis=1).var(ddof=1))

P("=" * 88); P("r18 — 통합척도 검정 (원논문 2.2/2.3의 구성개념 논리)"); P("=" * 88)

# ── (1) 현장 안전행동 통합지수 ──
P("\n" + "=" * 88); P("[1] 현장 안전행동 통합지수 = 리커트 4개 표준화 평균"); P("=" * 88)
alpha4 = cronbach(LIK4)
P(f"\n  Cronbach's α (4개 항목) = {alpha4:.3f}   {'→ 내적 일관성 확보(≥0.7)' if alpha4 >= .7 else '→ 0.7 미만, 참고용'}")
d["행동지수"] = z(d[LIK4].astype(float)).mean(axis=1)
P(f"  상관: " + ", ".join(f"{a[:2]}-{b[:2]} {d[a].corr(d[b]):.2f}"
                        for i, a in enumerate(LIK4) for b in LIK4[i+1:]))
P("\n  사다리:")
show(nb_one(["행동지수"], "행동지수"), "① 단독 (offset만)")
show(nb_one(["행동지수"] + SITE, "행동지수"), "② + 현장특성·지역")
show(nb_one(["행동지수"] + SITE + VA + ["위험성평가수준"] + VM, "행동지수"), "③ 완전 모형")
P("\n  비교 — 개별 투입시 (r17): 4개 전부 비유의 (p=0.31~0.75)")

# ── (2) 내부체계 통합지수 ──
P("\n" + "=" * 88); P("[2] 내부 안전관리체계 통합지수 = 조직+위원회+인증 (0~3점)"); P("=" * 88)
d["체계지수"] = d[VA].astype(float).sum(axis=1)
P(f"\n  분포: {dict(d.체계지수.value_counts().sort_index().astype(int))}")
show(nb_one(["체계지수"], "체계지수"), "① 단독")
show(nb_one(["체계지수"] + SITE, "체계지수"), "② + 현장특성·지역")
show(nb_one(["체계지수"] + SITE + LIK4 + ["위험성평가수준"] + VM, "체계지수"), "③ 완전 모형")
P("\n  분해 — 지수에서 인증을 빼면?")
d["체계지수_인증제외"] = d[["안전조직수준", "위원회수준"]].astype(float).sum(axis=1)
show(nb_one(["체계지수_인증제외"] + SITE, "체계지수_인증제외"), "  (조직+위원회만) +현장특성")
show(nb_one(["체계지수_인증제외", "인증보유"] + SITE, "인증보유"), "  인증 (조직·위원회 통제)")

# ── (3) ML 절단점 재검정 ──
P("\n" + "=" * 88); P("[3] ML(ALE)이 찾은 변수별 절단점 — 일괄 ≤3이 아니라 변수마다 다름"); P("=" * 88)
P("\n  ALE 부호전환 지점: 작업반장 2→3 / 정리정돈 3→4 / 위원회 0→1")
d["반장low2"] = (d.작업반장기여 <= 2).astype(int)
P(f"\n  작업반장기여 ≤2 (n={int(d.반장low2.sum())}):")
show(nb_one(["반장low2"], "반장low2"), "  ① 단독")
show(nb_one(["반장low2"] + SITE, "반장low2"), "  ② + 현장특성·지역")
show(nb_one(["반장low2"] + SITE + VA + ["위험성평가수준"] + [v for v in LIK4 if v != "작업반장기여"] + VM,
            "반장low2"), "  ③ 완전 모형")

# 행동지수 절단: 하위 20%
thr = d.행동지수.quantile(0.2)
d["행동low"] = (d.행동지수 <= thr).astype(int)
P(f"\n  행동지수 하위 20% (n={int(d.행동low.sum())}):")
show(nb_one(["행동low"], "행동low"), "  ① 단독")
show(nb_one(["행동low"] + SITE, "행동low"), "  ② + 현장특성·지역")
show(nb_one(["행동low"] + SITE + VA + ["위험성평가수준"] + VM, "행동low"), "  ③ 완전 모형")

# ── (4) 인증 + 행동지수 동시 모형 (최종 후보 모형) ──
P("\n" + "=" * 88); P("[4] 최종 후보 모형: 인증 + 행동지수 동시 투입"); P("=" * 88)
cols = ["인증보유", "행동지수"] + SITE + ["안전조직수준", "위원회수준", "위험성평가수준"] + VM
X = sm.add_constant(z(d[list(dict.fromkeys(cols))].astype(float)), has_constant="add")
m = sm.GLM(Y, X, family=sm.families.NegativeBinomial(alpha=1.0), offset=OFF, var_weights=W).fit(scale="X2")
for v in ["인증보유", "행동지수", "위험성평가수준"]:
    b, se, p = m.params[v], m.bse[v], m.pvalues[v]
    st = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "†" if p < .10 else ""
    P(f"    {v:<14} IRR {np.exp(b):.3f} [{np.exp(b-1.96*se):.3f}, {np.exp(b+1.96*se):.3f}]  p={p:.4f}{st}")

P("\n✓ 저장: " + str(REPORT))
