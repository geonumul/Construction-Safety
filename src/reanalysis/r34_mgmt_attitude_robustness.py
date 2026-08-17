# -*- coding: utf-8 -*-
"""r34 — 경영진태도(r30) 강건성 배터리

인증 효과에 썼던 검증 방식(교차산업 재현·시차통제·다중사양·무작위화추론)을
경영진태도에도 동일하게 적용. r30은 딱 한 번 돌린 결과라 아직 "확정"이라
부를 수 없음 — 이번이 그 검증.

A. 제조·서비스업 교차 재현 (n=5,806) — 건설업 밖에서도 같은 패턴이 나오는가
B. 2020년 재해 통제 (건설업) — 시간 선후 점검
C. 다중 사양(무가중/군집SE/준포아송/HC1) — 건설업
D. 무작위화 추론 (500회 순열) — 우연일 가능성 정량화
"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"; BASE = HERE.parent.parent
REPORT = OUT / "r34_report.txt"; log = []
def P(s=""):
    print(s, flush=True); log.append(str(s)); REPORT.write_text("\n".join(log), encoding="utf-8")

def num(s): return pd.to_numeric(s, errors="coerce")
def z(X): return (X - X.mean()) / X.std(ddof=0)
def show(m, v, nm, n):
    b, se, p = m.params[v], m.bse[v], m.pvalues[v]
    st = "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else "†" if p<.10 else ""
    P(f"    {nm:<40} IRR {np.exp(b):.3f} [{np.exp(b-1.96*se):.3f}, {np.exp(b+1.96*se):.3f}]  p={p:.4f}{st}  n={n}")

P("=" * 92); P("r34 — 경영진태도 강건성 배터리"); P("=" * 92)

# ═══════════ A. 제조·서비스업 교차 재현 ═══════════
P("\n" + "=" * 92); P("[A] 제조·서비스업 교차 재현"); P("=" * 92)
frames = []
for nm, ind in [("ind2.csv", "서비스"), ("ind3.csv", "제조")]:
    t = pd.read_csv(f"C:/temp_extract_ss/{nm}", encoding="cp949", low_memory=False)
    t["_industry"] = ind; frames.append(t)
mf = pd.concat(frames, ignore_index=True)
mf["y21"] = num(mf.Q27_3_1).fillna(0) + num(mf.Q27_3_2).fillna(0) + num(mf.Q27_3_3).fillna(0)
allnan = mf[["Q27_3_1", "Q27_3_2", "Q27_3_3"]].apply(num).isna().all(axis=1)
mf["N"] = num(mf.Q1_1).replace([99999, 999], np.nan)
mf["cert"] = ((num(mf.Q13_1) == 1) | (num(mf.Q13_2) == 1)).astype(int)
mgm = mf[["Q17_1", "Q17_2", "Q17_3"]].apply(num).where(lambda x: (x >= 1) & (x <= 5))
mf["mgmt"] = z(mgm.astype(float)).mean(axis=1)
mf["WT"] = num(mf.WT2)
keep = (~allnan) & mf.N.notna() & (mf.N > 0) & (mf.y21 <= mf.N) & mf.WT.notna() & mf.mgmt.notna()
mf = mf.loc[keep].reset_index(drop=True)
P(f"\n  정제 후 n={len(mf)} (서비스 {int((mf._industry=='서비스').sum())} + 제조 {int((mf._industry=='제조').sum())})")

sz = pd.get_dummies(num(mf.SQ3), prefix="규모", dtype=int).iloc[:, 1:]
rg = pd.get_dummies(num(mf.SQ5), prefix="지역", dtype=int).iloc[:, 1:] if "SQ5" in mf.columns else pd.DataFrame(index=mf.index)
ind_d = pd.get_dummies(mf._industry, prefix="산업", dtype=int).iloc[:, 1:]
C = pd.concat([sz, rg, ind_d], axis=1)

def nbm(cols_extra, target, df_=None, w=True):
    df_ = mf if df_ is None else df_
    Xd = pd.concat([df_[cols_extra], C.loc[df_.index]], axis=1).astype(float)
    Xd = Xd.loc[:, Xd.std() > 0]
    X = sm.add_constant(z(Xd), has_constant="add")
    kw = dict(offset=np.log(df_.N.values))
    if w: kw["var_weights"] = df_.WT.values
    m = sm.GLM(df_.y21, X, family=sm.families.NegativeBinomial(alpha=1.0), **kw).fit(scale="X2")
    return m, len(df_)

m, n = nbm(["mgmt"], "mgmt"); show(m, "mgmt", "경영진태도 (전체, 규모·지역·산업 보정)", n)
m, n = nbm(["mgmt", "cert"], "mgmt"); show(m, "mgmt", "  └ 인증 동시투입", n)
m, n = nbm(["mgmt", "cert"], "cert"); show(m, "cert", "  └ 같은 모형 인증", n)
for indus in ("제조", "서비스"):
    s = mf[mf._industry == indus]
    m, n = nbm(["mgmt"], "mgmt", s); show(m, "mgmt", f"  {indus}업만", n)

# ═══════════ B. 건설업 2020년 재해 통제 ═══════════
P("\n" + "=" * 92); P("[B] 건설업 — 2020년 재해 통제 (시간 선후 점검)"); P("=" * 92)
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
mgc = r[["Q16_1", "Q16_2", "Q16_3"]].apply(num).where(lambda x: (x >= 1) & (x <= 5))
r["mgmt"] = z(mgc.astype(float)).mean(axis=1)
szc = pd.get_dummies(num(r.SQ2).map({1:1,2:2,3:3,4:3}), prefix="규모", dtype=int).iloc[:, 1:]
prc = pd.get_dummies(num(r.Q1_5), prefix="공정", dtype=int).iloc[:, 1:]
rgc = pd.get_dummies(num(r.SQ3), prefix="지역", dtype=int).iloc[:, 1:]
Cc = pd.concat([szc, prc, rgc], axis=1)
sub2 = r.loc[~y20nan & r.mgmt.notna()].copy()
def nbc(extra, target, dv, df_):
    Xd = pd.concat([df_[extra], Cc.loc[df_.index]], axis=1).astype(float)
    Xd = Xd.loc[:, Xd.std() > 0]
    X = sm.add_constant(z(Xd), has_constant="add")
    m = sm.GLM(df_[dv], X, family=sm.families.NegativeBinomial(alpha=1.0),
               offset=np.log(df_.N.values), var_weights=df_.WT.values).fit(scale="X2")
    return m, len(df_)
P(f"\n  2020 응답 가능 {len(sub2)}건")
m, n = nbc(["mgmt"], "mgmt", "y20", sub2); show(m, "mgmt", "경영진태도 → 2020 재해율", n)
sub2["y20z"] = np.log1p(sub2.y20 / sub2.N)
m, n = nbc(["mgmt", "y20z"], "mgmt", "y21", sub2); show(m, "mgmt", "경영진태도 → 2021 | 2020통제", n)

# ═══════════ C. 다중 사양 (건설업) ═══════════
P("\n" + "=" * 92); P("[C] 다중 사양 — 건설업 (r30 기본모형 대비)"); P("=" * 92)
o = pd.read_csv(OUT / "reanalysis_data.csv", encoding="utf-8-sig")
o["사고건수"] = (r.Q27_3_1.fillna(0) + r.Q27_3_2.fillna(0) + r.Q27_3_3.fillna(0)).values
o["WT2"] = pd.to_numeric(r.WT2, errors="coerce").values
o["경영진태도"] = r["mgmt"].values if len(r) == len(o) else mgc.reindex(o.index)
BASEL = {"공사규모": 2, "발주처": 2, "기성공정률": 3, "공사종류": 7}
dum = {c: pd.get_dummies(o[c], prefix=c, dtype=int).drop(columns=[f"{c}_{b}"], errors="ignore")
       for c, b in BASEL.items()}
reg = pd.get_dummies(o["지역"], prefix="지역", dtype=int).drop(columns=["지역_1"], errors="ignore")
d = pd.concat([o] + list(dum.values()) + [reg], axis=1); d = d.loc[:, ~d.columns.duplicated()]
SITE = sum([list(v.columns) for v in dum.values()], []) + list(reg.columns) + ["외국인비율"]

def fit_spec(weighted, family, cov_type, cluster=None):
    dd = d.dropna(subset=["경영진태도"] + SITE)
    keep = [c for c in SITE if dd[c].astype(float).std(ddof=0) > 0]
    X = sm.add_constant(z(dd[["경영진태도"] + keep].astype(float)), has_constant="add")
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

m, n = fit_spec(True, "nb", "default"); show(m, "경영진태도", "① 기본(가중NB, r30과 동일)", n)
m, n = fit_spec(False, "nb", "default"); show(m, "경영진태도", "② 비가중 NB", n)
m, n = fit_spec(True, "poisson", "default"); show(m, "경영진태도", "③ 가중 준포아송", n)
m, n = fit_spec(True, "nb", "HC1"); show(m, "경영진태도", "④ 가중NB + HC1 강건SE", n)
dd_cl = d.dropna(subset=["경영진태도"] + SITE)
m, n = fit_spec(True, "nb", "cluster", cluster="지역"); show(m, "경영진태도", "⑤ 가중NB + 지역군집SE", n)

# ═══════════ D. 무작위화 추론 ═══════════
P("\n" + "=" * 92); P("[D] 무작위화 추론 (500회, 지역 층내 셔플)"); P("=" * 92)
dd = d.dropna(subset=["경영진태도"] + SITE).copy()
keep = [c for c in SITE if dd[c].astype(float).std(ddof=0) > 0]
def fit_b(mgmt_col):
    X = sm.add_constant(z(dd[[mgmt_col] + keep].astype(float)), has_constant="add")
    m = sm.GLM(dd["사고건수"], X, family=sm.families.NegativeBinomial(alpha=1.0),
               offset=np.log(dd["종사자수"].values), var_weights=dd["WT2"].values).fit(scale="X2")
    return m.params[mgmt_col]
obs_b = fit_b("경영진태도")
rng = np.random.default_rng(42)
region_col = [c for c in dd.columns if c.startswith("지역_")]
null_b = []
for i in range(500):
    dd["_shuf"] = dd.groupby([c for c in region_col] if region_col else np.ones(len(dd)))["경영진태도"].transform(
        lambda x: rng.permutation(x.values))
    try:
        null_b.append(fit_b("_shuf"))
    except Exception:
        pass
null_b = np.array(null_b)
p_ri = (np.sum(null_b <= obs_b) + 1) / (len(null_b) + 1)  # 보호방향(음수) 가설이므로 왼쪽꼬리
P(f"  관측 beta={obs_b:+.4f}   귀무분포 평균={null_b.mean():+.4f}  sd={null_b.std():.4f}")
P(f"  무작위화 추론 p={p_ri:.4f}  (n_perm={len(null_b)})")

P("\n✓ 저장: " + str(REPORT))
