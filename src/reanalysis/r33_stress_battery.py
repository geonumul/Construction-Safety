# -*- coding: utf-8 -*-
"""r33 — 미사용 변수 최종: 스트레스 배터리 (Q15_1_1~7 심각도, Q15_2_1~7 관리노력)

181컬럼 전수 감사 결과 마지막까지 완전 미사용으로 남아있던 14문항. 응답률 100%
(1502/1502, 무응답 0) — 이 데이터셋에서 가장 결측 적은 배터리다.
7개 영역: 고객감정노동/장시간노동/시간압박/고용불안정성/직장내괴롭힘/
직장내신체적폭력/직장내성폭력성희롱. 심각도-관리노력이 1:1 대응.

가설: 심각도는 재해율과 양(+)(피로·주의력저하 경로), 관리노력은 음(-)(보호).
"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"; BASE = HERE.parent.parent
REPORT = OUT / "r33_report.txt"; log = []
def P(s=""):
    print(s, flush=True); log.append(str(s)); REPORT.write_text("\n".join(log), encoding="utf-8")

BASEL = {"공사규모": 2, "발주처": 2, "기성공정률": 3, "공사종류": 7}
DOMAINS = ["감정노동", "장시간노동", "시간압박", "고용불안정성", "직장내괴롭힘", "신체적폭력", "성폭력성희롱"]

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

SEV = [f"Q15_1_{i}" for i in range(1, 8)]
EFF = [f"Q15_2_{i}" for i in range(1, 8)]
for i, nm in enumerate(DOMAINS, start=1):
    o[f"심각도_{nm}"] = lik(f"Q15_1_{i}").values
    o[f"관리_{nm}"] = lik(f"Q15_2_{i}").values

P("=" * 92); P("r33 — 스트레스 배터리(Q15) 최종 발굴"); P("=" * 92)
P("\n[0] 영역별 기술통계")
for nm in DOMAINS:
    sv, mv = o[f"심각도_{nm}"], o[f"관리_{nm}"]
    P(f"  {nm:<10} 심각도 평균{sv.mean():.2f}(n={sv.notna().sum()})   관리노력 평균{mv.mean():.2f}(n={mv.notna().sum()})")

SEVCOLS = [f"심각도_{nm}" for nm in DOMAINS]
EFFCOLS = [f"관리_{nm}" for nm in DOMAINS]
def alpha(df):
    k = df.shape[1]
    return k / (k - 1) * (1 - df.var(ddof=1).sum() / df.sum(axis=1).var(ddof=1))
P(f"\n  심각도 7문항 α={alpha(o[SEVCOLS].dropna()):.3f}   관리노력 7문항 α={alpha(o[EFFCOLS].dropna()):.3f}")

def z(X): return (X - X.mean()) / X.std(ddof=0)
o["스트레스심각도"] = z(o[SEVCOLS].astype(float)).mean(axis=1)
o["스트레스관리노력"] = z(o[EFFCOLS].astype(float)).mean(axis=1)

dum = {c: pd.get_dummies(o[c], prefix=c, dtype=int).drop(columns=[f"{c}_{b}"], errors="ignore")
       for c, b in BASEL.items()}
reg = pd.get_dummies(o["지역"], prefix="지역", dtype=int).drop(columns=["지역_1"], errors="ignore")
d = pd.concat([o] + list(dum.values()) + [reg], axis=1); d = d.loc[:, ~d.columns.duplicated()]
SITE = sum([list(v.columns) for v in dum.values()], []) + list(reg.columns) + ["외국인비율"]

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
    P(f"    {nm:<28} IRR {irr:.3f} [{lo:.3f}, {hi:.3f}]  p={p:.4f}{st}  (n={n})")

P("\n" + "=" * 92); P("[1] 스트레스 심각도 → 재해율"); P("=" * 92)
show(nb_one(["스트레스심각도"], "스트레스심각도"), "심각도 단독")
show(nb_one(["스트레스심각도"] + SITE, "스트레스심각도"), "심각도 + 현장특성")
show(nb_one(["스트레스심각도", "인증보유"] + SITE, "스트레스심각도"), "  └ 인증 보정 후")

P("\n[2] 스트레스 관리노력 → 재해율")
show(nb_one(["스트레스관리노력"], "스트레스관리노력"), "관리노력 단독")
show(nb_one(["스트레스관리노력"] + SITE, "스트레스관리노력"), "관리노력 + 현장특성")
show(nb_one(["스트레스관리노력", "스트레스심각도"] + SITE, "스트레스관리노력"), "  └ 심각도 보정 후")
show(nb_one(["스트레스관리노력", "스트레스심각도"] + SITE, "스트레스심각도"), "  └ 같은 모형 심각도")

P("\n[3] 영역별 개별 (현장특성 보정)")
for nm in DOMAINS:
    show(nb_one([f"심각도_{nm}"] + SITE, f"심각도_{nm}"), f"심각도_{nm}")
for nm in DOMAINS:
    show(nb_one([f"관리_{nm}"] + SITE, f"관리_{nm}"), f"관리_{nm}")

P("\n[4] 인증·경영진태도와의 관계")
mg_raw = r[[f"Q16_{i}" for i in [1, 2, 3]]].apply(pd.to_numeric, errors="coerce")
mg_raw = mg_raw.where((mg_raw >= 1) & (mg_raw <= 5))
d["경영진태도_r33"] = z(mg_raw.astype(float)).mean(axis=1).values
for c in ["스트레스심각도", "스트레스관리노력"]:
    r1 = d[["인증보유", c]].dropna().corr().iloc[0, 1]
    r2 = d[["경영진태도_r33", c]].dropna().corr().iloc[0, 1]
    P(f"    {c:<12} vs 인증보유 r={r1:+.3f}   vs 경영진태도 r={r2:+.3f}")

P("\n✓ 저장: " + str(REPORT))
