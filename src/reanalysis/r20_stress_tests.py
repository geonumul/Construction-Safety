# -*- coding: utf-8 -*-
"""r20 — (A) 외부개입 추가 각도 (B) 죽는 주장 구제 시도 (C) 행동지수 강건성 (D) 인증 희석 추적"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"; BASE = HERE.parent.parent
REPORT = OUT / "r20_report.txt"; log = []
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
o["경상"] = r.Q27_3_1.fillna(0).values
o["중대"] = (r.Q27_3_2.fillna(0) + r.Q27_3_3.fillna(0)).values
o["WT2"] = pd.to_numeric(r.WT2, errors="coerce").values
q13 = [c for c in r.columns if c.startswith("Q13_")]
H = r[q13].apply(pd.to_numeric, errors="coerce").replace(999, np.nan)
H = H.where((H >= 1) & (H <= 5))
o["위험지수"] = H.mean(axis=1).values
acc_items = [c for c in q13 if int(c.split("_")[1]) in list(range(1, 8)) + [18, 19, 20]]
o["사고형위험"] = H[acc_items].mean(axis=1).values   # 소음~붕괴·기계·감전 (사고 관련)

dum = {c: pd.get_dummies(o[c], prefix=c, dtype=int).drop(columns=[f"{c}_{b}"], errors="ignore")
       for c, b in BASEL.items()}
reg = pd.get_dummies(o["지역"], prefix="지역", dtype=int).drop(columns=["지역_1"], errors="ignore")
d = pd.concat([o] + list(dum.values()) + [reg], axis=1); d = d.loc[:, ~d.columns.duplicated()]
SITE = sum([list(v.columns) for v in dum.values()], []) + list(reg.columns) + ["외국인비율"]
MINC = list(dum["공사규모"].columns) + list(dum["기성공정률"].columns) + ["외국인비율"]
def z(X): return (X - X.mean()) / X.std(ddof=0)
d["행동지수"] = z(d[LIK4].astype(float)).mean(axis=1)

def nb(cols, target, yy=None, w=None, sub=None, family=None, cov=None):
    dd = d if sub is None else d.loc[sub]
    cols = list(dict.fromkeys(cols)); dd = dd.dropna(subset=cols)
    cols = [c for c in cols if dd[c].astype(float).std() > 0]   # 층 내 분산 0 제거
    X = sm.add_constant(z(dd[cols].astype(float)), has_constant="add")
    fam = family or sm.families.NegativeBinomial(alpha=1.0)
    kw = dict(cov_type="cluster", cov_kwds={"groups": dd["지역"].values}) if cov == "cl" else {}
    m = sm.GLM(dd["사고건수"] if yy is None else dd[yy], X, family=fam,
               offset=np.log(dd["종사자수"].values),
               var_weights=dd["WT2"].values if w is None else w).fit(scale="X2", **kw)
    b, se, p = m.params[target], m.bse[target], m.pvalues[target]
    return np.exp(b), np.exp(b-1.96*se), np.exp(b+1.96*se), p, len(dd)

def show(t, nm):
    irr, lo, hi, p, n = t
    st = "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else "†" if p<.10 else ""
    P(f"    {nm:<42} IRR {irr:.3f} [{lo:.3f}, {hi:.3f}]  p={p:.4f}{st}  n={n}")

# ═══════════ A. 외부개입 추가 각도 ═══════════
P("=" * 90); P("A. 외부개입 — 추가 각도"); P("=" * 90)

P("\n[A1] 개입 개수 (0~3) 용량-반응")
d["개입수"] = d[VM].astype(int).sum(axis=1)
for k in range(4):
    m_ = d.개입수 == k
    P(f"    {k}개 수혜: n={int(m_.sum()):>4}  재해율 {d.사고건수[m_].sum()/d.종사자수[m_].sum()*100:.3f}%")
show(nb(["개입수"] + SITE, "개입수"), "개입수 (선형, 보정)")

P("\n[A2] 조합별 (기준: 아무것도 안 받음)")
d["감독지원둘다"] = ((d.고용노동부감독 == 1) & (d.안전보건공단지원 == 1)).astype(int)
show(nb(["감독지원둘다"] + SITE, "감독지원둘다"), "감독+지원 동시 수혜")

P("\n[A3] 전문지도 — 법정 의무 구간(소규모 50~120억)만")
sub_s = (d.공사규모 == 1)
show(nb(["전문지도"] + MINC + list(reg.columns), "전문지도", sub=sub_s), "전문지도 (의무 구간 내)")
P("    → 의무 구간에서 미수혜 = 법 미이행. 그래도 효과 없음 = 지도의 내용 문제 가능성")

P("\n[A4] 심각도별 외부개입 (완전보정)")
for yy, nm in [("경상", "경상(653건)"), ("중대", "중대(46건)")]:
    for v in VM:
        show(nb([v] + SITE + VA + VB, v, yy=yy), f"{v} → {nm}")

P("\n[A5] 감독 × 위험인식 (위험 인식 높은 현장에서는 감독이 듣나)")
d["감독×위험"] = z(d[["고용노동부감독"]].astype(float))["고용노동부감독"] * z(d[["위험지수"]].astype(float))["위험지수"]
show(nb(["감독×위험", "고용노동부감독", "위험지수"] + SITE, "감독×위험"), "감독×위험인식 상호작용")

# ═══════════ B. 죽는 주장 구제 시도 ═══════════
P("\n" + "=" * 90); P("B. 죽는 주장 — 마지막 구제 시도"); P("=" * 90)

P("\n[B1] 인증×고용노동부감독 — 미니 사양곡선 (8가지)")
d["인증×감독"] = z(d[["인증보유"]].astype(float))["인증보유"] * z(d[["고용노동부감독"]].astype(float))["고용노동부감독"]
base = SITE + VA + VB + VM
specs = [("가중+지역", base, None, None),
         ("가중+지역+위험지수", base + ["위험지수"], None, None),
         ("무가중+지역", base, np.ones(len(d)), None),
         ("가중+지역 HC1아님 클러스터SE", base, None, "cl")]
for nm, cols, w, cov in specs:
    show(nb(cols + ["인증×감독"], "인증×감독", w=w, cov=cov), nm)
show(nb(MINC + ["인증보유", "고용노동부감독", "인증×감독"], "인증×감독"), "최소통제")
show(nb(base + ["인증×감독"], "인증×감독", family=sm.families.Poisson()), "포아송")

P("\n[B2] 작업반장기여×전문지도 — 동일 사양")
d["반장×지도"] = z(d[["작업반장기여"]].astype(float))["작업반장기여"] * z(d[["전문지도"]].astype(float))["전문지도"]
show(nb(base + ["반장×지도"], "반장×지도"), "가중+지역")
show(nb(base + ["위험지수", "반장×지도"], "반장×지도"), "가중+지역+위험지수")
show(nb(MINC + ["작업반장기여", "전문지도", "반장×지도"], "반장×지도"), "최소통제")

P("\n[B3] '방어층 깊이' 기울기 — 스위스치즈의 대체 표현 (가산적)")
d["방어층"] = d[VA].astype(int).sum(axis=1) + (d.행동지수 >= d.행동지수.median()).astype(int)
for k in sorted(d.방어층.unique()):
    m_ = d.방어층 == k
    P(f"    {int(k)}층: n={int(m_.sum()):>4}  재해율 {d.사고건수[m_].sum()/d.종사자수[m_].sum()*100:.3f}%")
show(nb(["방어층"] + SITE, "방어층"), "방어층 수 (선형, 보정)")
show(nb(["방어층", "위험지수"] + SITE, "방어층"), "방어층 수 (+위험인식)")

P("\n[B4] 축간 상호작용: 인증×행동지수 (체계와 행동의 결합)")
d["인증×행동"] = z(d[["인증보유"]].astype(float))["인증보유"] * d["행동지수"]
show(nb(SITE + ["인증보유", "행동지수", "위험지수", "인증×행동"], "인증×행동"), "인증×행동지수")

# ═══════════ C. 조건1: 행동지수 부활의 강건성 ═══════════
P("\n" + "=" * 90); P("C. 행동지수(위험인식 보정 시 유의) — 여러 각도"); P("=" * 90)

P("\n[C1] 사양별")
show(nb(["행동지수", "위험지수"] + SITE, "행동지수"), "기본 (가중+지역+위험선형)")
show(nb(["행동지수", "위험지수"] + SITE, "행동지수", w=np.ones(len(d))), "무가중")
show(nb(["행동지수", "위험지수"] + SITE, "행동지수", family=sm.families.Poisson()), "포아송")
show(nb(["행동지수", "위험지수"] + SITE, "행동지수", cov="cl"), "지역 클러스터 SE")
show(nb(["행동지수", "사고형위험"] + SITE, "행동지수"), "사고형 위험만 보정(10항목)")
d["위험3분위"] = pd.qcut(d.위험지수, 3, labels=[1, 2, 3]).astype(int)
t3 = pd.get_dummies(d.위험3분위, prefix="위험T", dtype=int).drop(columns=["위험T_1"])
d = pd.concat([d, t3], axis=1)
show(nb(["행동지수"] + list(t3.columns) + SITE, "행동지수"), "위험 3분위 더미 보정")
show(nb(["행동지수", "위험지수"] + SITE + VA + ["위험성평가수준"] + VM, "행동지수"), "완전 모형(+인증 등)")

P("\n[C2] 위험인식 3분위 층별 (행동지수 효과)")
for t in (1, 2, 3):
    sub_ = d.위험3분위 == t
    show(nb(["행동지수"] + MINC, "행동지수", sub=sub_), f"  위험인식 {t}분위 내")

# ═══════════ D. 조건2: 인증 최포화 p=0.054 희석 추적 ═══════════
P("\n" + "=" * 90); P("D. 인증 — 최포화에서 누가 희석하나"); P("=" * 90)
hz = ["위험지수"]
steps = [("① 현장특성+위험인식", SITE + hz),
         ("② +행동지수(합성)", SITE + hz + ["행동지수"]),
         ("③ +행동 개별 4개", SITE + hz + LIK4),
         ("④ +위험성평가", SITE + hz + LIK4 + ["위험성평가수준"]),
         ("⑤ +외부개입 3", SITE + hz + LIK4 + ["위험성평가수준"] + VM),
         ("⑥ +조직·위원회 (최포화)", SITE + hz + LIK4 + ["위험성평가수준"] + VM + ["안전조직수준", "위원회수준"])]
for nm, cols in steps:
    show(nb(cols + ["인증보유"], "인증보유"), nm)
show(nb(steps[-1][1] + ["인증보유"], "인증보유", cov="cl"), "⑥ 최포화 + 클러스터 SE")
P(f"\n    참고 EPV: 재해 699건 / 최포화 파라미터 약 {len(steps[-1][1])+2}개 = {699/(len(steps[-1][1])+2):.1f}")
d["체계지수"] = d[VA].astype(int).sum(axis=1)
show(nb(SITE + hz + LIK4 + ["위험성평가수준"] + VM + ["체계지수"], "체계지수"), "대안 주지표: 체계지수 (최포화)")
P("\n✓ 저장: " + str(REPORT))
