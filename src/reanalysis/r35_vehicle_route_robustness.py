# -*- coding: utf-8 -*-
"""r35 — 차량통로구분(r30) 강건성 배터리

건설업 특유 문항이라 교차산업 재현은 불가능(일반 조사표에 아예 없음).
대신: A. 2020년 재해 시차통제  B. 다중 사양  C. 무작위화 추론  D. 규모별 이질성
"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"; BASE = HERE.parent.parent
REPORT = OUT / "r35_report.txt"; log = []
def P(s=""):
    print(s, flush=True); log.append(str(s)); REPORT.write_text("\n".join(log), encoding="utf-8")

def num(s): return pd.to_numeric(s, errors="coerce")
def z(X): return (X - X.mean()) / X.std(ddof=0)
def show(m, v, nm, n):
    b, se, p = m.params[v], m.bse[v], m.pvalues[v]
    st = "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else "†" if p<.10 else ""
    P(f"    {nm:<40} IRR {np.exp(b):.3f} [{np.exp(b-1.96*se):.3f}, {np.exp(b+1.96*se):.3f}]  p={p:.4f}{st}  n={n}")

P("=" * 92); P("r35 — 차량통로구분 강건성 배터리 (건설업 특유 문항, 교차산업 재현 불가)"); P("=" * 92)

cst = pd.read_csv(BASE / "data" / "raw_2021.csv", encoding="cp949", low_memory=False)
r = cst.loc[~(num(cst.Q27_3_1).isna() & num(cst.Q27_3_2).isna() & num(cst.Q27_3_3).isna())]
r = r.loc[num(r.Q27_3_3) != 30]; r = r.loc[num(r.Q6) != 9]
r = r.loc[~(num(r.Q10).isin([4, 9]) | (num(r.Q10_1) == 9))]
r = r.loc[r.Q14.notna()]; r = r.loc[num(r.Q9) != 9]
r = r.loc[~(r[["Q4_1", "Q4_2", "Q4_3", "Q4_4"]].apply(num) == 99999).any(axis=1)].reset_index(drop=True)
r["y21"] = num(r.Q27_3_1).fillna(0) + num(r.Q27_3_2).fillna(0) + num(r.Q27_3_3).fillna(0)
r["y20"] = num(r.Q27_1_1).fillna(0) + num(r.Q27_1_2).fillna(0) + num(r.Q27_1_3).fillna(0)
y20nan = r[["Q27_1_1", "Q27_1_2", "Q27_1_3"]].apply(num).isna().all(axis=1)
r["N"] = num(r.Q4_1); r["WT"] = num(r.WT2)
q15v = num(r.Q16_15).where(lambda x: (x >= 1) & (x <= 5))
r["route"] = q15v

o = pd.read_csv(OUT / "reanalysis_data.csv", encoding="utf-8-sig")
o["사고건수"] = r["y21"].values
o["WT2"] = r["WT"].values
o["차량통로구분"] = r["route"].values
BASEL = {"공사규모": 2, "발주처": 2, "기성공정률": 3, "공사종류": 7}
dum = {c: pd.get_dummies(o[c], prefix=c, dtype=int).drop(columns=[f"{c}_{b}"], errors="ignore")
       for c, b in BASEL.items()}
reg = pd.get_dummies(o["지역"], prefix="지역", dtype=int).drop(columns=["지역_1"], errors="ignore")
d = pd.concat([o] + list(dum.values()) + [reg], axis=1); d = d.loc[:, ~d.columns.duplicated()]
SITE = sum([list(v.columns) for v in dum.values()], []) + list(reg.columns) + ["외국인비율"]

# ═══════════ A. 시차통제 ═══════════
P("\n" + "=" * 92); P("[A] 2020년 재해 통제 (시간 선후 점검)"); P("=" * 92)
szc = pd.get_dummies(num(r.SQ2).map({1:1,2:2,3:3,4:3}), prefix="규모", dtype=int).iloc[:, 1:]
prc = pd.get_dummies(num(r.Q1_5), prefix="공정", dtype=int).iloc[:, 1:]
rgc = pd.get_dummies(num(r.SQ3), prefix="지역", dtype=int).iloc[:, 1:]
Cc = pd.concat([szc, prc, rgc], axis=1)
sub2 = r.loc[~y20nan & r.route.notna()].copy()
def nbc(extra, target, dv, df_):
    Xd = pd.concat([df_[extra], Cc.loc[df_.index]], axis=1).astype(float)
    Xd = Xd.loc[:, Xd.std() > 0]
    X = sm.add_constant(z(Xd), has_constant="add")
    m = sm.GLM(df_[dv], X, family=sm.families.NegativeBinomial(alpha=1.0),
               offset=np.log(df_.N.values), var_weights=df_.WT.values).fit(scale="X2")
    return m, len(df_)
P(f"\n  2020 응답 가능 {len(sub2)}건")
m, n = nbc(["route"], "route", "y20", sub2); show(m, "route", "차량통로구분 → 2020 재해율", n)
sub2["y20z"] = np.log1p(sub2.y20 / sub2.N)
m, n = nbc(["route", "y20z"], "route", "y21", sub2); show(m, "route", "차량통로구분 → 2021 | 2020통제", n)

# ═══════════ B. 다중 사양 ═══════════
P("\n" + "=" * 92); P("[B] 다중 사양"); P("=" * 92)
def fit_spec(weighted, family, cov_type, cluster=None):
    dd = d.dropna(subset=["차량통로구분"] + SITE)
    keep = [c for c in SITE if dd[c].astype(float).std(ddof=0) > 0]
    X = sm.add_constant(z(dd[["차량통로구분"] + keep].astype(float)), has_constant="add")
    off = np.log(dd["종사자수"].values)
    fam = sm.families.Poisson() if family == "poisson" else sm.families.NegativeBinomial(alpha=1.0)
    kw = {}
    if weighted: kw["var_weights"] = dd["WT2"].values
    m = sm.GLM(dd["사고건수"], X, family=fam, offset=off, **kw)
    if cov_type == "cluster":
        res = m.fit(cov_type="cluster", cov_kwds={"groups": dd[cluster]})
    elif cov_type == "HC1":
        res = m.fit(cov_type="HC1")
    else:
        res = m.fit(scale="X2")
    return res, len(dd)

m, n = fit_spec(True, "nb", "default"); show(m, "차량통로구분", "① 기본(가중NB, r30과 동일)", n)
m, n = fit_spec(False, "nb", "default"); show(m, "차량통로구분", "② 비가중 NB", n)
m, n = fit_spec(True, "poisson", "default"); show(m, "차량통로구분", "③ 가중 준포아송", n)
m, n = fit_spec(True, "nb", "HC1"); show(m, "차량통로구분", "④ 가중NB + HC1 강건SE", n)
m, n = fit_spec(True, "nb", "cluster", cluster="지역"); show(m, "차량통로구분", "⑤ 가중NB + 지역군집SE", n)
m, n = fit_spec(True, "nb", "cluster", cluster="공사종류"); show(m, "차량통로구분", "⑥ 가중NB + 공사종류군집SE", n)

# ═══════════ C. 무작위화 추론 ═══════════
P("\n" + "=" * 92); P("[C] 무작위화 추론 (500회, 지역 층내 셔플)"); P("=" * 92)
dd = d.dropna(subset=["차량통로구분"] + SITE).copy()
keep = [c for c in SITE if dd[c].astype(float).std(ddof=0) > 0]
def fit_b(col):
    X = sm.add_constant(z(dd[[col] + keep].astype(float)), has_constant="add")
    m = sm.GLM(dd["사고건수"], X, family=sm.families.NegativeBinomial(alpha=1.0),
               offset=np.log(dd["종사자수"].values), var_weights=dd["WT2"].values).fit(scale="X2")
    return m.params[col]
obs_b = fit_b("차량통로구분")
rng = np.random.default_rng(42)
region_col = [c for c in dd.columns if c.startswith("지역_")]
null_b = []
for i in range(500):
    dd["_shuf"] = dd.groupby(region_col if region_col else np.ones(len(dd)))["차량통로구분"].transform(
        lambda x: rng.permutation(x.values))
    try:
        null_b.append(fit_b("_shuf"))
    except Exception:
        pass
null_b = np.array(null_b)
p_ri = (np.sum(null_b <= obs_b) + 1) / (len(null_b) + 1)
P(f"  관측 beta={obs_b:+.4f}   귀무분포 평균={null_b.mean():+.4f}  sd={null_b.std():.4f}")
P(f"  무작위화 추론 p={p_ri:.4f}  (n_perm={len(null_b)})")

# ═══════════ D. 규모별 이질성 ═══════════
P("\n" + "=" * 92); P("[D] 공사규모별 이질성 (효과가 특정 규모에만 있는지)"); P("=" * 92)
for sz in sorted(o["공사규모"].dropna().unique()):
    sub = d[d["공사규모"] == sz]
    dds = sub.dropna(subset=["차량통로구분"] + SITE)
    keep = [c for c in SITE if dds[c].astype(float).std(ddof=0) > 0]
    if len(dds) < 50 or len(keep) < 1:
        P(f"    규모={sz}: n={len(dds)} 부족, 생략"); continue
    X = sm.add_constant(z(dds[["차량통로구분"] + keep].astype(float)), has_constant="add")
    try:
        m = sm.GLM(dds["사고건수"], X, family=sm.families.NegativeBinomial(alpha=1.0),
                   offset=np.log(dds["종사자수"].values), var_weights=dds["WT2"].values).fit(scale="X2")
        show(m, "차량통로구분", f"규모={sz}", len(dds))
    except Exception as e:
        P(f"    규모={sz}: 적합 실패 ({e})")

P("\n✓ 저장: " + str(REPORT))
