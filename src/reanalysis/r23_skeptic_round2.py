# -*- coding: utf-8 -*-
"""r23 — r22 결과를 의심하는 회차

[A] 마진 분해 강건화: 정식 영절단 NB + 사양 변형 + 제조·서비스 재현
[B] 질병 대조 분해: 제조/서비스 각각에서 성립하나 (업종 편중 점검)
[C] 제조·서비스에 감독·지원 문항 있으면 → 인증×감독 재현 시험
[D] 정확 매칭(셀 고정효과) 추정 — 인과 방어 마지막 층
[E] 인증 개수(0/1/2) 추세 검정
[F] '비정기 문서작업이 최악' 패턴의 제조·서비스 재현
"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"; BASE = HERE.parent.parent
DL = Path(r"C:\Users\8268g\Downloads\[CSV] 제10차 산업안전보건_실태조사_제공용(230824) (1)")
REPORT = OUT / "r23_report.txt"; log = []
def P(s=""):
    print(s, flush=True); log.append(str(s)); REPORT.write_text("\n".join(log), encoding="utf-8")
def rd(p):
    for enc in ("cp949", "utf-8-sig"):
        try: return pd.read_csv(p, encoding=enc, low_memory=False)
        except Exception: continue
def num(s): return pd.to_numeric(s, errors="coerce")
def z(X): return (X - X.mean()) / X.std(ddof=0)

# ── 건설 준비 ──
raw = rd(BASE / "data" / "raw_2021.csv")
o = pd.read_csv(OUT / "reanalysis_data.csv", encoding="utf-8-sig")
r = raw.loc[~(num(raw.Q27_3_1).isna() & num(raw.Q27_3_2).isna() & num(raw.Q27_3_3).isna())]
r = r.loc[num(r.Q27_3_3) != 30]; r = r.loc[num(r.Q6) != 9]
r = r.loc[~(num(r.Q10).isin([4, 9]) | (num(r.Q10_1) == 9))]
r = r.loc[r.Q14.notna()]; r = r.loc[num(r.Q9) != 9]
r = r.loc[~(r[["Q4_1","Q4_2","Q4_3","Q4_4"]].apply(num) == 99999).any(axis=1)].reset_index(drop=True)
o = o.copy()
o["y21"] = (num(r.Q27_3_1).fillna(0) + num(r.Q27_3_2).fillna(0) + num(r.Q27_3_3).fillna(0)).values
o["WT"] = num(r.WT2).values
q13 = [c for c in r.columns if c.startswith("Q13_")]
Hc = r[q13].apply(num).replace(999, np.nan); o["hz"] = Hc.where((Hc>=1)&(Hc<=5)).mean(axis=1).values
o["kosha"] = (num(r.Q12_1) == 1).astype(int).values
o["iso"] = (num(r.Q12_2) == 1).astype(int).values
o["cert_n"] = o.kosha + o.iso

BASEL = {"공사규모": 2, "발주처": 2, "기성공정률": 3, "공사종류": 7}
parts = [pd.get_dummies(o[c], prefix=c, dtype=int).drop(columns=[f"{c}_{b}"], errors="ignore") for c, b in BASEL.items()]
parts.append(pd.get_dummies(o["지역"], prefix="지역", dtype=int).drop(columns=["지역_1"], errors="ignore"))
Cc = pd.concat(parts, axis=1); Cc = Cc.loc[:, ~Cc.columns.duplicated()]
dC = pd.concat([o, Cc], axis=1); dC = dC.loc[:, ~dC.columns.duplicated()]
CTRL = list(Cc.columns) + ["외국인비율", "hz"]

def nbfit(df, yv, cols, target, off, w, fam=None):
    cols = [c for c in dict.fromkeys(cols) if df[c].astype(float).std() > 0]
    X = sm.add_constant(z(df[cols].astype(float)), has_constant="add")
    m = sm.GLM(df[yv], X, family=fam or sm.families.NegativeBinomial(alpha=1.0),
               offset=off, var_weights=w).fit(scale="X2")
    return m.params[target], m.bse[target], m.pvalues[target], len(df)
def line(t, nm):
    b, se, p, n = t
    st = "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else "†" if p<.10 else ""
    P(f"    {nm:<44} {np.exp(b):.3f} [{np.exp(b-1.96*se):.3f}, {np.exp(b+1.96*se):.3f}]  p={p:.4f}{st}  n={n}")

# ═════ [A] 마진 분해 강건화 ═════
P("=" * 92); P("[A] 강도 마진 결과 의심하기"); P("=" * 92)
P("\n  [A1] 정식 영절단 음이항 (근사 아님)")
try:
    from statsmodels.discrete.truncated_model import TruncatedLFNegativeBinomialP
    pos = dC[o.y21 > 0].copy()
    cols = [c for c in ["인증보유"] + CTRL if pos[c].astype(float).std() > 0]
    Xp = sm.add_constant(z(pos[cols].astype(float)), has_constant="add")
    mt = TruncatedLFNegativeBinomialP(pos.y21.values, Xp, truncation=0,
                                      offset=np.log(pos.종사자수.values)).fit(disp=0, maxiter=500)
    b, se, p = mt.params[Xp.columns.get_loc("인증보유")], mt.bse[Xp.columns.get_loc("인증보유")], mt.pvalues[Xp.columns.get_loc("인증보유")]
    st = "*" if p < .05 else "†" if p < .10 else ""
    P(f"    영절단NB 인증: IRR {np.exp(b):.3f} [{np.exp(b-1.96*se):.3f}, {np.exp(b+1.96*se):.3f}]  p={p:.4f}{st}  (r22 근사값 0.882 p=0.013 과 비교)")
except Exception as e:
    P(f"    영절단 적합 실패({type(e).__name__}) — 근사값 유지, 한계 명시")

P("\n  [A2] 사양 변형 (강도 마진, 발생 현장 n=390)")
pos = dC[o.y21 > 0]
line(nbfit(pos, "y21", ["인증보유"] + CTRL, "인증보유", np.log(pos.종사자수.values), pos.WT.values), "가중 (기본)")
line(nbfit(pos, "y21", ["인증보유"] + CTRL, "인증보유", np.log(pos.종사자수.values), np.ones(len(pos))), "무가중")
line(nbfit(pos, "y21", ["인증보유"] + [c for c in CTRL if not c.startswith("지역")], "인증보유",
           np.log(pos.종사자수.values), pos.WT.values), "지역 제외")
line(nbfit(pos, "y21", ["인증보유"] + CTRL, "인증보유", np.log(pos.종사자수.values), pos.WT.values,
           fam=sm.families.Poisson()), "포아송")

# 제조·서비스 재현
P("\n  [A3] 마진 분해의 제조·서비스 재현")
frames = []
for fn, ind in [("제10차 산업안전보건 실태조사_raw data_제조업_230824.csv", "제조"),
                ("제10차 산업안전보건 실태조사_raw data_서비스업_230824.csv", "서비스")]:
    t = rd(DL / fn); t["_ind"] = ind; frames.append(t)
mfall = pd.concat(frames, ignore_index=True)
m2 = pd.DataFrame()
m2["y21"] = num(mfall.Q27_3_1).fillna(0) + num(mfall.Q27_3_2).fillna(0) + num(mfall.Q27_3_3).fillna(0)
allnan = mfall[["Q27_3_1","Q27_3_2","Q27_3_3"]].apply(num).isna().all(axis=1)
m2["N"] = num(mfall.Q1_1).replace([99999, 999], np.nan)
m2["cert"] = ((num(mfall.Q13_1) == 1) | (num(mfall.Q13_2) == 1)).astype(int)
q14 = [c for c in mfall.columns if c.startswith("Q14_") and c.count("_") == 1]
H = mfall[q14].apply(num).replace(999, np.nan); m2["hz"] = H.where((H>=1)&(H<=5)).mean(axis=1)
m2["WT"] = num(mfall.WT2); m2["SQ3"] = num(mfall.SQ3); m2["SQ5"] = num(mfall.get("SQ5", 1))
m2["_ind"] = mfall._ind.values
m2["pw"] = num(mfall.Q15)
ok = (~allnan) & m2.N.notna() & (m2.N > 0) & (m2.y21 <= m2.N) & m2.WT.notna()
m2 = m2.loc[ok].reset_index(drop=True)
sz = pd.get_dummies(m2.SQ3, prefix="sz", dtype=int).iloc[:, 1:]
rg = pd.get_dummies(m2.SQ5, prefix="rg", dtype=int).iloc[:, 1:]
ind_d = pd.get_dummies(m2._ind, prefix="ind", dtype=int).iloc[:, 1:]
dM = pd.concat([m2, sz, rg, ind_d], axis=1)
CTRLM = list(sz.columns) + list(rg.columns) + list(ind_d.columns) + ["hz"]
dM["logN"] = np.log(dM.N)
Xl = sm.add_constant(z(dM[["cert", "logN"] + CTRLM].astype(float)), has_constant="add")
mlg = sm.GLM((dM.y21 > 0).astype(float), Xl, family=sm.families.Binomial(), var_weights=dM.WT.values).fit()
b, se, p = mlg.params["cert"], mlg.bse["cert"], mlg.pvalues["cert"]
P(f"    발생 마진(로짓):  OR  {np.exp(b):.3f} [{np.exp(b-1.96*se):.3f}, {np.exp(b+1.96*se):.3f}]  p={p:.4f}")
posM = dM[dM.y21 > 0]
line(nbfit(posM, "y21", ["cert"] + CTRLM, "cert", np.log(posM.N.values), posM.WT.values), "강도 마진(발생 사업장 내)")

# ═════ [B] 질병 대조 분해 ═════
P("\n" + "=" * 92); P("[B] 질병 대조 의심하기 — 제조/서비스 분리"); P("=" * 92)
key = "Q27_4" if "Q27_4_1" in mfall.columns else "Q27_2"
m2["dis"] = (num(mfall[f"{key}_1"]).fillna(0) + num(mfall[f"{key}_2"]).fillna(0)
             + num(mfall[f"{key}_3"]).fillna(0)).loc[ok].values
dM["dis"] = m2.dis.values
for ind in ("제조", "서비스"):
    s = dM[dM._ind == ind]
    P(f"\n  [{ind}] 질병 {int(s.dis.sum())}건")
    line(nbfit(s, "dis", ["cert"] + [c for c in CTRLM if not c.startswith("ind")], "cert",
               np.log(s.N.values), s.WT.values), f"  인증 → 질병 ({ind})")
    line(nbfit(s, "y21", ["cert"] + [c for c in CTRLM if not c.startswith("ind")], "cert",
               np.log(s.N.values), s.WT.values), f"  인증 → 사고 ({ind})")

# ═════ [C] 제조·서비스에 감독 문항 있나 ═════
P("\n" + "=" * 92); P("[C] 인증×감독 재현 가능성 — 제조·서비스 감독 문항 탐색"); P("=" * 92)
cb = pd.read_excel(DL / "★ 제10차 산업안전보건 실태조사_코드북_230824.xlsx", sheet_name="제조서비스업", header=None)
cb.columns = ["v", "d", "c", "val"]; cb["v"] = cb["v"].ffill(); cb["d"] = cb["d"].ffill()
hits = cb[cb["d"].astype(str).str.contains("근로감독|고용노동부|공단|산업안전보건공단", na=False)][["v", "d"]].drop_duplicates("v")
if len(hits):
    for _, x in hits.iterrows(): P(f"    [{x.v}] {str(x.d)[:60]}")
    insp_col = None
    for _, x in hits.iterrows():
        if "감독" in str(x.d) and "관리" not in str(x.d):
            insp_col = x.v; break
    if insp_col and insp_col in mfall.columns:
        dM["insp"] = (num(mfall[insp_col]).loc[ok].values == 1).astype(int)
        dM["cert×insp"] = z(dM[["cert"]].astype(float))["cert"] * z(dM[["insp"]].astype(float))["insp"]
        line(nbfit(dM, "y21", ["cert", "insp", "cert×insp"] + CTRLM, "cert×insp",
                   np.log(dM.N.values), dM.WT.values), f"인증×감독({insp_col}) 재현")
    else:
        P("    → 감독 수혜 문항 특정 실패")
else:
    P("    → 감독·공단 문항 없음. 인증×감독은 건설업 한정 탐색 결과로 유지")

# ═════ [D] 정확 매칭 (셀 고정효과) ═════
P("\n" + "=" * 92); P("[D] 정확 매칭 — 규모×공종×공정(3구간) 셀 내 비교"); P("=" * 92)
o["공정3"] = o.기성공정률.map({1:1,2:1,3:2,4:2,5:3,6:3})
o["cell"] = o.공사규모.astype(str) + "_" + o.공사종류.astype(str) + "_" + o.공정3.astype(str)
vc = o.groupby("cell").인증보유.agg(["mean", "size"])
good = vc[(vc["mean"] > 0) & (vc["mean"] < 1)].index
sub = dC[o.cell.isin(good)].copy(); sub["cell"] = o.cell[o.cell.isin(good)]
cd = pd.get_dummies(sub.cell, prefix="c", dtype=int).iloc[:, 1:]
sub2 = pd.concat([sub, cd], axis=1)
P(f"    셀 {len(vc)}개 중 인증·비인증 공존 셀 {len(good)}개, 사업장 {len(sub)}/{len(o)} 유지")
line(nbfit(sub2, "y21", ["인증보유", "외국인비율", "hz"] + list(cd.columns), "인증보유",
           np.log(sub.종사자수.values), sub.WT.values), "셀 고정효과 (정확매칭 등가)")

# ═════ [E] 인증 개수 추세 ═════
P("\n" + "=" * 92); P("[E] 용량-반응: 인증 개수 0/1/2"); P("=" * 92)
line(nbfit(dC, "y21", ["cert_n"] + CTRL, "cert_n", np.log(o.종사자수.values), o.WT.values), "건설: 인증 개수(선형 추세)")
m2["cert_n"] = ((num(mfall.Q13_1) == 1).astype(int) + (num(mfall.Q13_2) == 1).astype(int)).loc[ok].values
dM["cert_n"] = m2.cert_n.values
line(nbfit(dM, "y21", ["cert_n"] + CTRLM, "cert_n", np.log(dM.N.values), dM.WT.values), "제조·서비스: 인증 개수")

# ═════ [F] 비정기 문서작업 최악 패턴 재현 ═════
P("\n" + "=" * 92); P("[F] '비정기 문서작업이 최악' — 제조·서비스 원시 재해율"); P("=" * 92)
for k, nm in [(1, "실시 안 함"), (2, "비정기 실시"), (3, "정기 실시")]:
    s = m2[m2.pw == k]
    if len(s):
        P(f"    {nm:<10} n={len(s):>5}  재해율 {s.y21.sum()/s.N.sum()*100:.3f}%")
P("\n✓ 저장: " + str(REPORT))
