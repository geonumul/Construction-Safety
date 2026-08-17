# -*- coding: utf-8 -*-
"""r32 — 미사용 변수 전수 마무리: Q5(노조)·Q17_1-3(작업반장 배터리 잔여)·
Q23/24(협력업체·원청 관계)·Q28(애로사항)·Q32/33(법 인지도)

r30(Q16)·r31(Q25/26)에 이어 raw_2021.csv 181컬럼 중 아직 안 건드린 나머지를
훑는다. 목적은 같다 — 신규성 보강용 새 각도 탐색.

Q17_1~3: 작업반장 배터리 4문항 중 3문항 미사용(★역할인지/★역량/★조직지원).
  기존엔 Q17_4(재해예방기여)만 씀.
Q23_1,2 / Q24_1,2: 협력업체·원청과의 안전소통·지원 관계 (4문항, 전부 미사용)
Q28_1~3: 안전보건업무 애로사항 순위(범주형) → "예산부족", "경영진관심부족"
  더미로 변환해 정식 검정(지난 대화의 탐색적 기술통계를 정식 회귀로 승격)
Q32/33: 개정법·중대재해처벌법 인지도 (전부 미사용)
Q5: 노동조합 유무 (미사용)
"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"; BASE = HERE.parent.parent
REPORT = OUT / "r32_report.txt"; log = []
def P(s=""):
    print(s, flush=True); log.append(str(s)); REPORT.write_text("\n".join(log), encoding="utf-8")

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

def lik(col):
    v = pd.to_numeric(r[col], errors="coerce")
    return v.where((v >= 1) & (v <= 5))

# Q17 잔여 3문항
o["작업반장_역할인지"] = lik("Q17_1").values
o["작업반장_역량"] = lik("Q17_2").values
o["작업반장_조직지원"] = lik("Q17_3").values
# Q23/24
o["협력업체_소통"] = lik("Q23_1").values
o["협력업체_지원"] = lik("Q23_2").values
o["원청_소통"] = lik("Q24_1").values
o["원청_지원"] = lik("Q24_2").values
# Q5 노조
q5 = pd.to_numeric(r["Q5"], errors="coerce")
o["노조있음"] = (q5.where(q5.isin([1, 2])) == 1).astype(float)
o.loc[q5.isna() | ~q5.isin([1, 2]), "노조있음"] = np.nan
# Q32/33 인지도
for c, nm in [("Q32", "개정법인지도"), ("Q33", "중처법인지도")]:
    v = pd.to_numeric(r[c], errors="coerce")
    o[nm] = v.where(v.isin([1, 2, 3, 4])).values
# Q28 애로사항 더미 (1~3순위 중 언급 여부)
budget_code, mgmt_codes = 3, [1, 2]  # 3=예산부족, 1=발주처관심부족, 2=현장소장관심부족
q28 = r[["Q28_1", "Q28_2", "Q28_3"]].apply(pd.to_numeric, errors="coerce")
o["애로_예산부족"] = q28.isin([budget_code]).any(axis=1).astype(float)
o["애로_경영진관심부족"] = q28.isin(mgmt_codes).any(axis=1).astype(float)
o["애로_근로자인식부족"] = q28.isin([5]).any(axis=1).astype(float)

dum = {c: pd.get_dummies(o[c], prefix=c, dtype=int).drop(columns=[f"{c}_{b}"], errors="ignore")
       for c, b in BASEL.items()}
reg = pd.get_dummies(o["지역"], prefix="지역", dtype=int).drop(columns=["지역_1"], errors="ignore")
d = pd.concat([o] + list(dum.values()) + [reg], axis=1); d = d.loc[:, ~d.columns.duplicated()]
SITE = sum([list(v.columns) for v in dum.values()], []) + list(reg.columns) + ["외국인비율"]

def z(X): return (X - X.mean()) / X.std(ddof=0)

def nb_one(cols, target):
    dd = d.dropna(subset=cols)
    keep = [c for c in cols if c == target or dd[c].astype(float).std(ddof=0) > 0]
    X = sm.add_constant(z(dd[keep].astype(float)), has_constant="add")
    m = sm.GLM(dd["사고건수"], X, family=sm.families.NegativeBinomial(alpha=1.0),
               offset=np.log(dd["종사자수"].values), var_weights=dd["WT2"].values).fit(scale="X2")
    b, se, p = m.params[target], m.bse[target], m.pvalues[target]
    return np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), p, len(dd)

def show(t, nm):
    irr, lo, hi, p, n = t
    st = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "†" if p < .10 else ""
    P(f"    {nm:<24} IRR {irr:.3f} [{lo:.3f}, {hi:.3f}]  p={p:.4f}{st}  (n={n})")

P("=" * 92); P("r32 — 미사용 변수 마무리: Q5·Q17(1-3)·Q23/24·Q28·Q32/33"); P("=" * 92)

P("\n[1] 작업반장 배터리 잔여 3문항 → 재해율 (+현장특성)")
FOREMAN = ["작업반장_역할인지", "작업반장_역량", "작업반장_조직지원"]
for c in FOREMAN:
    show(nb_one([c] + SITE, c), c)
o2 = o.copy()
d["작업반장_구조지수"] = z(d[FOREMAN].astype(float)).mean(axis=1)
show(nb_one(["작업반장_구조지수"] + SITE, "작업반장_구조지수"), "작업반장_구조지수(3문항 평균)")
show(nb_one(["작업반장_구조지수", "작업반장기여"] + SITE, "작업반장_구조지수"), "  └ 기존 작업반장기여 보정 후")
corr = d[["작업반장_구조지수", "작업반장기여"]].dropna().corr().iloc[0, 1]
P(f"    (참고: 작업반장_구조지수 vs 기존 작업반장기여 상관 r={corr:+.3f})")

P("\n[2] 협력업체·원청 관계 4문항 → 재해율 (+현장특성)")
for c in ["협력업체_소통", "협력업체_지원", "원청_소통", "원청_지원"]:
    show(nb_one([c] + SITE, c), c)

P("\n[3] 노동조합 유무 → 재해율")
show(nb_one(["노조있음"] + SITE, "노조있음"), "노조있음")
show(nb_one(["노조있음", "인증보유"] + SITE, "노조있음"), "  └ 인증 보정 후")

P("\n[4] 법 인지도 → 재해율 (역인과 가능성 유의: 재해 겪은 곳이 법을 더 알 수도)")
for c in ["개정법인지도", "중처법인지도"]:
    show(nb_one([c] + SITE, c), c)

P("\n[5] 안전보건업무 애로사항 (1~3순위 언급 더미) → 재해율")
for c in ["애로_예산부족", "애로_경영진관심부족", "애로_근로자인식부족"]:
    show(nb_one([c] + SITE, c), c)
    show(nb_one([c, "인증보유"] + SITE, c), f"  └ 인증 보정 후 {c}")

P("\n[6] '경영진관심부족' 애로 ↔ r30 경영진태도 지수의 정합성 (동일 개념 다른 측정)")
if "경영진태도" not in d.columns:
    MGMT = [f"Q17_{i}" for i in [1,2,3]]  # placeholder, will overwrite below with correct cols
mg_raw = r[[f"Q16_{i}" for i in [1, 2, 3]]].apply(pd.to_numeric, errors="coerce")
mg_raw = mg_raw.where((mg_raw >= 1) & (mg_raw <= 5))
d["경영진태도_r32"] = z(mg_raw.astype(float)).mean(axis=1).values
sub = d[["애로_경영진관심부족", "경영진태도_r32"]].dropna()
m = sm.Logit(sub["애로_경영진관심부족"], sm.add_constant(z(sub[["경영진태도_r32"]]))).fit(disp=0)
P(f"    경영진태도(r30) 점수 → '경영진관심부족'을 애로사항으로 꼽을 확률")
P(f"    beta={m.params['경영진태도_r32']:+.4f}  p={m.pvalues['경영진태도_r32']:.4f}"
  f"  (음수+유의면 두 측정이 서로 정합 — 태도 좋다고 답한 곳이 애로사항도 안 꼽음)")

P("\n✓ 저장: " + str(REPORT))
