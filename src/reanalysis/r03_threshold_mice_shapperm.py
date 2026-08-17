# -*- coding: utf-8 -*-
"""r03 — (A) 정리정돈 임계 더미  (B) MICE 민감도  (C) SHAP 상호작용 순열검정"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"; OUT.mkdir(exist_ok=True)
BASE = HERE.parent.parent
SEED = 42

REPORT = OUT / "r03_report.txt"
log = []
def P(s=""):
    print(s, flush=True); log.append(str(s))
    REPORT.write_text("\n".join(log), encoding="utf-8")   # 중단돼도 남도록 매번 저장

o = pd.read_csv(OUT / "reanalysis_data.csv", encoding="utf-8-sig")
VARS_A = ["안전조직수준", "위원회수준", "인증보유"]
VARS_B = ["위험성평가수준", "교육훈련도움", "정리정돈상태", "작업중지권", "작업반장기여"]
VARS_MOD = ["전문지도", "고용노동부감독", "안전보건공단지원"]
BASEL = {"공사규모": 2, "발주처": 2, "기성공정률": 3, "공사종류": 7}

def design(d, exposure=True, region=True):
    X = d.copy(); parts = []
    for c, b in BASEL.items():
        parts.append(pd.get_dummies(X[c], prefix=c, dtype=int).drop(columns=[f"{c}_{b}"], errors="ignore"))
    if region:
        parts.append(pd.get_dummies(X["지역"], prefix="지역", dtype=int).drop(columns=["지역_1"], errors="ignore"))
    ctrl = ["외국인비율"] + (["log종사자수"] if exposure else [])
    return pd.concat([X[ctrl]] + parts, axis=1), list(pd.concat([X[ctrl]] + parts, axis=1).columns)

def z(X): return (X - X.mean()) / X.std(ddof=0)

def fit(d, cols):
    X = sm.add_constant(z(d[cols].astype(float)), has_constant="add")
    return sm.Logit(d["accident"].astype(float), X).fit(disp=False, maxiter=300)


# ============================================================
P("=" * 80); P("(A) 정리정돈 임계 더미 vs 연속형"); P("=" * 80)
# ============================================================
dist = o.정리정돈상태.value_counts().sort_index()
rate = o.groupby("정리정돈상태").accident.mean()
P("\n  척도값별 분포와 사고율")
P(f"  {'점수':>4} {'n':>6} {'사고율':>8}")
for k in sorted(dist.index):
    P(f"  {k:>4} {dist[k]:>6} {rate[k]*100:>7.1f}%")

for cut in (3, 4):
    lo = (o.정리정돈상태 <= cut)
    P(f"\n  ≤{cut} 집단: n={lo.sum()} ({lo.mean()*100:.1f}%)  사고율 {o[lo].accident.mean()*100:.1f}%"
      f"  vs  ≥{cut+1} 집단 {o[~lo].accident.mean()*100:.1f}%")

P("\n  ── M4 회귀 (통제세트별) ──")
P(f"  {'설정':<28} {'정리정돈 지표':<16} {'beta':>9} {'p':>8} {'OR':>7} {'AIC':>9}")
best = {}
for tag, (ex, rg) in {"A. 원논문": (False, False), "B. +노출량": (True, False),
                      "C. +노출량+지역": (True, True)}.items():
    ctrlX, ctrl = design(o, ex, rg)
    d = pd.concat([o, ctrlX.loc[:, ~ctrlX.columns.duplicated()]], axis=1)
    d = d.loc[:, ~d.columns.duplicated()]
    for spec in ("연속형", "≤3 더미", "≤4 더미"):
        dd = d.copy()
        if spec == "연속형":
            var, cols = "정리정돈상태", ctrl + VARS_A + VARS_B + VARS_MOD
        else:
            cut = 3 if "3" in spec else 4
            var = f"정리정돈_low{cut}"
            dd[var] = (dd.정리정돈상태 <= cut).astype(int)
            cols = ctrl + VARS_A + [v for v in VARS_B if v != "정리정돈상태"] + [var] + VARS_MOD
        m = fit(dd, cols)
        b, p = m.params[var], m.pvalues[var]
        st = "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else "†" if p<.10 else ""
        P(f"  {tag:<28} {spec:<16} {b:>+9.4f} {p:>8.4f}{st:<3} {np.exp(b):>6.3f} {m.aic:>9.2f}")
        best[(tag, spec)] = (b, p, m.aic)
    P()

P("  ★비선형성 검정: 연속형 대비 임계더미 AIC 개선폭")
for tag in ("A. 원논문", "B. +노출량", "C. +노출량+지역"):
    a0 = best[(tag, "연속형")][2]
    P(f"    {tag:<20} 연속형 {a0:.2f} | ≤3더미 {best[(tag,'≤3 더미')][2]:.2f} "
      f"({best[(tag,'≤3 더미')][2]-a0:+.2f}) | ≤4더미 {best[(tag,'≤4 더미')][2]:.2f} "
      f"({best[(tag,'≤4 더미')][2]-a0:+.2f})")


# ============================================================
P("\n\n" + "=" * 80); P("(B) MICE 민감도 — 목록별 삭제 vs 다중대체"); P("=" * 80)
# ============================================================
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer

raw = pd.read_csv(BASE / "data" / "raw_2021.csv", encoding="cp949")
r = raw.loc[~(raw.Q27_3_1.isna() & raw.Q27_3_2.isna() & raw.Q27_3_3.isna())]
r = r.loc[r.Q27_3_3 != 30].reset_index(drop=True)
P(f"\n  대체 대상 표본: {len(r)}  (종속변수 판단가능 사례 전체)")
P(f"  목록별 삭제 표본: {len(o)}   → {len(r)-len(o)}건({(len(r)-len(o))/len(r)*100:.1f}%)이 삭제되었음")

m2 = pd.DataFrame(index=r.index)
m2["accident"] = ((r.Q27_3_1.fillna(0)+r.Q27_3_2.fillna(0)+r.Q27_3_3.fillna(0)) >= 1).astype(int)
m2["안전조직수준"] = np.where(r.Q6 == 9, np.nan, ((r.Q6 == 1) | (r.Q7_1 == 1)).astype(float))
m2["위원회수준"] = np.where(r.Q10.isin([4, 9]) | (r.Q10_1 == 9), np.nan,
                        ((r.Q10.isin([1, 2])) & (r.Q10_1 == 1)).astype(float))
m2["인증보유"] = ((r.Q12_1 == 1) | (r.Q12_2 == 1)).astype(float)
def _risk(x):
    if pd.isna(x.Q14): return np.nan
    if x.Q14 == 1: return 0.0
    if x.Q14 in (2, 3):
        if x.Q14_2_2 == 1: return 2.0
        if x.Q14_2_2 == 2: return 1.0
    return np.nan
m2["위험성평가수준"] = r.apply(_risk, axis=1)
for c, q in [("교육훈련도움","Q16_10"),("정리정돈상태","Q16_14"),("작업중지권","Q16_17"),("작업반장기여","Q17_4")]:
    m2[c] = r[q].astype(float)
m2["전문지도"] = np.where(r.Q9 == 9, np.nan, (r.Q9 == 1).astype(float))
m2["고용노동부감독"] = (r.Q30 == 1).astype(float)
m2["안전보건공단지원"] = (r.Q31 == 1).astype(float)
m2["공사규모"] = r.SQ2.map({1:1,2:2,3:3,4:3}).astype(float)
m2["발주처"] = r.Q1_4.map({1:1,2:1,3:2,4:3,5:3}).astype(float)
m2["기성공정률"] = r.Q1_5.astype(float)
m2["공사종류"] = r.Q2.map({1:1,2:2,3:3,4:4,5:4,6:5,7:5,8:5,9:6,10:6,11:7,12:7}).astype(float)
hc = r.Q4_1.astype(float).replace(99999, np.nan)
fw = r.Q4_3.astype(float).replace(99999, np.nan)
m2["log종사자수"] = np.log(hc)
m2["외국인비율"] = (fw / hc * 100)
m2["지역"] = r.SQ3.astype(float)
P(f"  결측 있는 변수: {dict(m2.isna().sum()[m2.isna().sum()>0])}")

ests = []
for i in range(5):
    imp = IterativeImputer(max_iter=15, random_state=SEED + i, sample_posterior=True)
    filled = pd.DataFrame(imp.fit_transform(m2), columns=m2.columns)
    for c in ["안전조직수준","위원회수준","인증보유","전문지도","고용노동부감독","안전보건공단지원"]:
        filled[c] = (filled[c] > 0.5).astype(int)
    for c in ["공사규모","발주처","기성공정률","공사종류","지역"]:
        filled[c] = filled[c].round().clip(m2[c].min(), m2[c].max()).astype(int)
    filled["위험성평가수준"] = filled["위험성평가수준"].round().clip(0, 2)
    ctrlX, ctrl = design(filled, True, True)
    d = pd.concat([filled, ctrlX.loc[:, ~ctrlX.columns.duplicated()]], axis=1)
    d = d.loc[:, ~d.columns.duplicated()]
    m = fit(d, ctrl + VARS_A + VARS_B + VARS_MOD)
    ests.append(m.params[VARS_A+VARS_B+VARS_MOD+["log종사자수","외국인비율"]])

E = pd.DataFrame(ests)
ctrlX, ctrl = design(o, True, True)
dl = pd.concat([o, ctrlX.loc[:, ~ctrlX.columns.duplicated()]], axis=1); dl = dl.loc[:, ~dl.columns.duplicated()]
ml = fit(dl, ctrl + VARS_A + VARS_B + VARS_MOD)
P(f"\n  {'변수':<16} {'목록삭제 beta':>14} {'MICE 평균 beta':>16} {'차이':>9}")
for v in VARS_A + VARS_B + VARS_MOD + ["log종사자수", "외국인비율"]:
    P(f"  {v:<16} {ml.params[v]:>+14.4f} {E[v].mean():>+16.4f} {E[v].mean()-ml.params[v]:>+9.4f}")
P(f"\n  → 부호 뒤집힘: {sum(np.sign(E[v].mean()) != np.sign(ml.params[v]) for v in VARS_A+VARS_B+VARS_MOD)}개 / 11개")


# ============================================================
P("\n\n" + "=" * 80); P("(C) SHAP 상호작용 순열검정"); P("=" * 80)
# ============================================================
import shap
from sklearn.ensemble import RandomForestClassifier

ctrlX, ctrl = design(o, True, True)
X = pd.concat([o[VARS_A+VARS_B+VARS_MOD], ctrlX.loc[:, ~ctrlX.columns.duplicated()]], axis=1)
X = X.loc[:, ~X.columns.duplicated()]
y = o.accident.values
PAIR = ("인증보유", "고용노동부감독")
i1, i2 = X.columns.get_loc(PAIR[0]), X.columns.get_loc(PAIR[1])
SUB, NPERM, NEST = 250, 200, 60      # 1회 약 5초 → 총 17분
rng = np.random.default_rng(SEED)
sub = rng.choice(len(X), SUB, replace=False)

def inter(yy):
    rf = RandomForestClassifier(n_estimators=NEST, max_depth=8, min_samples_leaf=10,
                                random_state=SEED, n_jobs=-1).fit(X, yy)
    iv = shap.TreeExplainer(rf).shap_interaction_values(X.iloc[sub])
    iv = iv[..., 1] if iv.ndim == 4 else iv
    return np.abs(iv[:, i1, i2]).mean()

obs = inter(y)
P(f"\n  대상: {PAIR[0]} × {PAIR[1]}  (회귀 p=0.0216으로 24개 중 1위)")
P(f"  설정: RF {NEST}트리, SHAP 표본 {SUB}행, 순열 {NPERM}회")
P(f"  관측 mean|SHAP interaction| = {obs:.6f}")
null = []
for b in range(NPERM):
    null.append(inter(rng.permutation(y)))
    if (b + 1) % 25 == 0:
        cur = (np.sum(np.array(null) >= obs) + 1) / (len(null) + 1)
        P(f"    {b+1:>3}/{NPERM}회 … 잠정 p={cur:.4f}")
null = np.array(null)
pval = (np.sum(null >= obs) + 1) / (NPERM + 1)
P(f"\n  귀무분포: 평균 {null.mean():.6f}, SD {null.std():.6f}, 95분위 {np.percentile(null,95):.6f}")
P(f"  순열 p-value = {pval:.4f}   → {'유의' if pval < 0.05 else '★유의하지 않음'}")
P(f"  관측값의 귀무분포 내 백분위 = {stats.percentileofscore(null, obs):.1f}%")

(OUT / "r03_report.txt").write_text("\n".join(log), encoding="utf-8")
P(f"\n✓ 저장: {OUT/'r03_report.txt'}")
