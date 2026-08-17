# -*- coding: utf-8 -*-
"""r04 — 종속변수 재설계: 이진 → 사고 건수(음이항 + 노출량 offset)

이진 종속변수는 구조적으로 노출량에 지배된다.
건수 모형 + log(종사자수) offset 을 쓰면 모형이 '재해율'을 설명하게 되어
안전관리 변수의 순수 효과가 드러날 수 있다.
"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
BASE = HERE.parent.parent
REPORT = OUT / "r04_report.txt"

log = []
def P(s=""):
    print(s, flush=True); log.append(str(s)); REPORT.write_text("\n".join(log), encoding="utf-8")

VARS_A = ["안전조직수준", "위원회수준", "인증보유"]
VARS_B = ["위험성평가수준", "교육훈련도움", "정리정돈상태", "작업중지권", "작업반장기여"]
VARS_MOD = ["전문지도", "고용노동부감독", "안전보건공단지원"]
BASEL = {"공사규모": 2, "발주처": 2, "기성공정률": 3, "공사종류": 7}

# ── 원자료에서 건수 복원 ────────────────────────────────
raw = pd.read_csv(BASE / "data" / "raw_2021.csv", encoding="cp949")
o = pd.read_csv(OUT / "reanalysis_data.csv", encoding="utf-8-sig")

r = raw.loc[~(raw.Q27_3_1.isna() & raw.Q27_3_2.isna() & raw.Q27_3_3.isna())]
r = r.loc[r.Q27_3_3 != 30]
r = r.loc[r.Q6 != 9]
r = r.loc[~(r.Q10.isin([4, 9]) | (r.Q10_1 == 9))]
r = r.loc[r.Q14.notna()]
r = r.loc[r.Q9 != 9]
r = r.loc[~(r[["Q4_1", "Q4_2", "Q4_3", "Q4_4"]] == 99999).any(axis=1)].reset_index(drop=True)
assert len(r) == len(o) == 1372

o = o.copy()
o["사고건수"] = (r.Q27_3_1.fillna(0) + r.Q27_3_2.fillna(0) + r.Q27_3_3.fillna(0)).values
o["경상"] = r.Q27_3_1.fillna(0).values
o["중상"] = r.Q27_3_2.fillna(0).values
o["사망"] = r.Q27_3_3.fillna(0).values

P("=" * 80); P("r04 — 사고 건수 종속변수 (음이항 + 노출량 offset)"); P("=" * 80)
P(f"\n  n = {len(o)}")
P(f"\n  사고 건수 분포")
vc = o.사고건수.value_counts().sort_index()
for k in vc.index[:12]:
    P(f"    {int(k):>3}건: {vc[k]:>5}개 사업장 ({vc[k]/len(o)*100:5.1f}%)")
if len(vc) > 12:
    P(f"    12건 초과: {int((o.사고건수 > 11).sum())}개")
P(f"\n    총 사고 {int(o.사고건수.sum())}건 | 평균 {o.사고건수.mean():.3f} | 분산 {o.사고건수.var():.3f} "
  f"| 분산/평균 = {o.사고건수.var()/o.사고건수.mean():.2f}  (>1 이면 과산포 → 음이항 적합)")
P(f"    경상 {int(o.경상.sum())} | 중상 {int(o.중상.sum())} | 사망 {int(o.사망.sum())}")
P(f"\n  재해율(건수/종사자수) 평균 {(o.사고건수/o.종사자수).mean()*100:.3f}%  중앙값 {(o.사고건수/o.종사자수).median()*100:.3f}%")

# ── 설계행렬 ────────────────────────────────
def design(region=True):
    parts = []
    for c, b in BASEL.items():
        parts.append(pd.get_dummies(o[c], prefix=c, dtype=int).drop(columns=[f"{c}_{b}"], errors="ignore"))
    if region:
        parts.append(pd.get_dummies(o["지역"], prefix="지역", dtype=int).drop(columns=["지역_1"], errors="ignore"))
    X = pd.concat([o[["외국인비율"]]] + parts, axis=1)
    return X.loc[:, ~X.columns.duplicated()]

def z(X): return (X - X.mean()) / X.std(ddof=0)

def run(model, region, tag, offset=True):
    ctrl = design(region)
    cols = list(ctrl.columns) + VARS_A + VARS_B + VARS_MOD
    d = pd.concat([o, ctrl], axis=1); d = d.loc[:, ~d.columns.duplicated()]
    X = sm.add_constant(z(d[cols].astype(float)), has_constant="add")
    off = np.log(o.종사자수.values) if offset else None
    if model == "NB":
        m = sm.GLM(o.사고건수, X, family=sm.families.NegativeBinomial(alpha=1.0), offset=off).fit()
    else:
        m = sm.GLM(o.사고건수, X, family=sm.families.Poisson(), offset=off).fit()
    P(f"\n  ── {tag} ──   (n={len(o)}, 파라미터 {X.shape[1]})")
    P(f"     AIC={m.aic:.1f}  Deviance/df={m.deviance/m.df_resid:.3f}")
    P(f"     {'변수':<16} {'beta':>9} {'SE':>8} {'p':>9} {'IRR':>8}")
    for v in VARS_A + VARS_B + VARS_MOD + ["외국인비율"]:
        b, se, p = m.params[v], m.bse[v], m.pvalues[v]
        st = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "†" if p < .10 else ""
        P(f"     {v:<16} {b:>+9.4f} {se:>8.4f} {p:>9.4f}{st:<3} {np.exp(b):>7.3f}")
    return m

P("\n" + "=" * 80); P("■ 사고 건수 ~ 안전관리 요인  (offset = log 종사자수)"); P("=" * 80)
m_nb = run("NB", True, "음이항 + 지역통제 + offset")
m_po = run("Poisson", True, "포아송 + 지역통제 + offset (비교용)")
m_nb_nr = run("NB", False, "음이항 + 지역 미통제 + offset")

# ── 사전 지정 상호작용 (확증 검정) ────────────────────────────────
P("\n" + "=" * 80); P("■ 사전 지정 상호작용 2개 (확증 검정, 다중검정 보정 불필요)"); P("=" * 80)
P("  H1  인증보유 × 고용노동부감독 : 형식적 순응이 중첩되면 예방 효과 없음/역효과")
P("      근거 Viswanathan et al.(2024), Hutchinson et al.(2022,2024), Bromley&Powell(2012)")
P("  H2  작업반장기여 × 전문지도  : 외부 기술지원은 현장 관리역량과 결합할 때 효과")
P("      근거 Fernandez-Muniz et al.(2014), Kvorning et al.(2015)")

ctrl = design(True)
d = pd.concat([o, ctrl], axis=1); d = d.loc[:, ~d.columns.duplicated()]
base = list(ctrl.columns) + VARS_A + VARS_B + VARS_MOD
for nm, a, b in [("H1 인증보유×고용노동부감독", "인증보유", "고용노동부감독"),
                 ("H2 작업반장기여×전문지도", "작업반장기여", "전문지도")]:
    dd = d.copy()
    key = f"{a}×{b}"
    dd[key] = z(dd[[a]].astype(float))[a] * z(dd[[b]].astype(float))[b]
    X = sm.add_constant(z(dd[base + [key]].astype(float)), has_constant="add")
    m = sm.GLM(o.사고건수, X, family=sm.families.NegativeBinomial(alpha=1.0),
               offset=np.log(o.종사자수.values)).fit()
    p = m.pvalues[key]
    st = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "†" if p < .10 else ""
    P(f"\n  {nm}")
    P(f"     beta={m.params[key]:+.4f}  SE={m.bse[key]:.4f}  p={p:.4f}{st}  IRR={np.exp(m.params[key]):.3f}")

P("\n\n✓ 저장: " + str(REPORT))
