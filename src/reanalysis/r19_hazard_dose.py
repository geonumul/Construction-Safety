# -*- coding: utf-8 -*-
"""r19 — 미사용 문항 발굴: 위험요인 프로파일(Q13) + 인력 강도(Q6_1/Q8/Q11)

Q13_1~19: 작업환경 위험요인 지각 (1~5) → 위험지수(hazard index)
  = 지금까지 없던 '현장 위험도'의 직접 측정. 이걸로:
  (1) 인증 효과가 위험도 보정 후에도 생존하는가  ← 최강 교란 검정
  (2) 위험도가 재해율을 예측하는가 (타당성)
  (3) 원논문 8.2의 역인과 주장 검정: '위험한 현장일수록 문서활동(위험성평가)을 늘린다'
  (4) 감독 표적화 검정: 감독이 위험한 현장으로 가는가
  (5) 행동지수(대리지표)가 위험도를 반영하는 것인가

인력 강도: 안전관리자 수(Q8_1), 전담직원 수(Q8_3), 관리감독자 수(Q11)
  → '유무'가 아니라 '밀도'의 용량-반응
"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"; BASE = HERE.parent.parent
REPORT = OUT / "r19_report.txt"; log = []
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

# ── 위험지수 ──
q13 = [c for c in r.columns if c.startswith("Q13_")]
H = r[q13].apply(pd.to_numeric, errors="coerce").replace(999, np.nan)
H = H.where((H >= 1) & (H <= 5))
valid = H.notna().sum(axis=1)
o["위험지수"] = H.mean(axis=1).values
P("=" * 88); P("r19 — 위험요인 프로파일 + 인력 강도"); P("=" * 88)
P(f"\n  Q13 항목 {len(q13)}개 발견. 항목 평균으로 위험지수 구성")
k = len(q13)
alpha = k/(k-1) * (1 - H.var(ddof=1).sum() / H.sum(axis=1).var(ddof=1))
P(f"  Cronbach's α = {alpha:.3f}   결측 없는 사업장 {int((valid==len(q13)).sum())}/{len(o)}")
P(f"  분포: mean {o.위험지수.mean():.2f}  sd {o.위험지수.std():.2f}  범위 [{o.위험지수.min():.2f}, {o.위험지수.max():.2f}]")

# ── 인력 강도 ──
for src, nm in [("Q6_1", "안전보건직원수"), ("Q8_1", "안전관리자수"), ("Q8_3", "전담직원수"), ("Q11", "관리감독자수")]:
    v = pd.to_numeric(r[src], errors="coerce").replace(999, np.nan)
    o[nm] = np.log1p(v).values
    o[nm + "_raw"] = v.values
    P(f"  {nm}: n유효 {int(v.notna().sum())}  중앙값 {v.median():.0f}  최대 {v.max():.0f}")

dum = {c: pd.get_dummies(o[c], prefix=c, dtype=int).drop(columns=[f"{c}_{b}"], errors="ignore")
       for c, b in BASEL.items()}
reg = pd.get_dummies(o["지역"], prefix="지역", dtype=int).drop(columns=["지역_1"], errors="ignore")
d = pd.concat([o] + list(dum.values()) + [reg], axis=1); d = d.loc[:, ~d.columns.duplicated()]
SITE = sum([list(v.columns) for v in dum.values()], []) + list(reg.columns) + ["외국인비율"]
def z(X): return (X - X.mean()) / X.std(ddof=0)

def nb_one(cols, target, sub=None):
    dd = d if sub is None else d.loc[sub]
    cols = list(dict.fromkeys(cols))
    dd = dd.dropna(subset=cols)
    X = sm.add_constant(z(dd[cols].astype(float)), has_constant="add")
    m = sm.GLM(dd["사고건수"], X, family=sm.families.NegativeBinomial(alpha=1.0),
               offset=np.log(dd["종사자수"].values), var_weights=dd["WT2"].values).fit(scale="X2")
    b, se, p = m.params[target], m.bse[target], m.pvalues[target]
    return np.exp(b), np.exp(b-1.96*se), np.exp(b+1.96*se), p, len(dd)

def show(t, nm):
    irr, lo, hi, p, n = t
    st = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "†" if p < .10 else ""
    P(f"    {nm:<40} IRR {irr:.3f} [{lo:.3f}, {hi:.3f}]  p={p:.4f}{st}  (n={n})")

# ── (1) 위험지수 타당성 ──
P("\n" + "=" * 88); P("[1] 위험지수 → 재해율 (타당성: 양(+)이어야 정상)"); P("=" * 88)
show(nb_one(["위험지수"], "위험지수"), "① 단독")
show(nb_one(["위험지수"] + SITE, "위험지수"), "② + 현장특성·지역")

# ── (2) 인증 효과, 위험도 보정 후 ──
P("\n" + "=" * 88); P("[2] ★인증 효과 — 위험지수까지 보정한 최강 검정"); P("=" * 88)
show(nb_one(["인증보유"] + SITE, "인증보유"), "위험지수 없이 (기존)")
show(nb_one(["인증보유", "위험지수"] + SITE, "인증보유"), "★위험지수 보정 후")
show(nb_one(["인증보유", "위험지수"] + SITE + [v for v in VA if v != "인증보유"] + VB + VM, "인증보유"),
     "★위험지수 + 완전 모형")

# ── (3) 원논문 8.2 역인과 주장 검정 ──
P("\n" + "=" * 88); P("[3] 원논문 8.2 검정: '위험한 현장일수록 문서활동(위험성평가)이 많다'"); P("=" * 88)
sub = d.dropna(subset=["위험지수"])
Xo = sm.add_constant(z(sub[SITE + ["log종사자수", "위험지수"]].astype(float)), has_constant="add")
mo = sm.OLS(sub["위험성평가수준"].astype(float), Xo).fit()
P(f"    위험지수 → 위험성평가수준:  beta={mo.params['위험지수']:+.4f}  p={mo.pvalues['위험지수']:.4f}"
  f"   {'★위험할수록 문서활동 증가 — 원논문 해석 지지' if mo.params['위험지수']>0 and mo.pvalues['위험지수']<.05 else ''}")
mo2 = sm.OLS(sub["정리정돈상태"].astype(float), Xo).fit()
P(f"    위험지수 → 정리정돈상태:   beta={mo2.params['위험지수']:+.4f}  p={mo2.pvalues['위험지수']:.4f}"
  f"   {'(위험한 현장일수록 정돈 불량)' if mo2.params['위험지수']<0 and mo2.pvalues['위험지수']<.05 else ''}")

# ── (4) 감독 표적화 ──
P("\n" + "=" * 88); P("[4] 감독은 위험한 현장으로 가는가"); P("=" * 88)
for tgt in VM:
    g = sm.Logit(sub[tgt].astype(float), Xo).fit(disp=0, maxiter=200)
    st = "**" if g.pvalues["위험지수"] < .01 else "*" if g.pvalues["위험지수"] < .05 else ""
    P(f"    위험지수 → {tgt:<10}  beta={g.params['위험지수']:+.4f}  p={g.pvalues['위험지수']:.4f}{st}")

# ── (5) 행동지수 대리 검정 ──
P("\n" + "=" * 88); P("[5] 행동지수(리커트 4개 평균)는 위험도의 반영인가"); P("=" * 88)
d["행동지수"] = z(d[LIK4].astype(float)).mean(axis=1)
show(nb_one(["행동지수"] + SITE, "행동지수"), "행동지수 (위험지수 없이)")
show(nb_one(["행동지수", "위험지수"] + SITE, "행동지수"), "행동지수 (위험지수 보정)")
show(nb_one(["행동지수", "위험지수"] + SITE, "위험지수"), "  └ 같은 모형의 위험지수")

# ── (6) 인력 강도 용량-반응 ──
P("\n" + "=" * 88); P("[6] 인력 강도 (log 인원수, 노출량·현장특성 보정)"); P("=" * 88)
for nm in ["안전보건직원수", "안전관리자수", "전담직원수", "관리감독자수"]:
    show(nb_one([nm] + SITE, nm), nm)
show(nb_one(["관리감독자수", "인증보유", "위험지수"] + SITE, "관리감독자수"), "관리감독자수 (인증·위험 보정)")
show(nb_one(["관리감독자수", "인증보유", "위험지수"] + SITE, "인증보유"), "  └ 같은 모형의 인증보유")

P("\n✓ 저장: " + str(REPORT))
