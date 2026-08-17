# -*- coding: utf-8 -*-
"""r21 — 의심 검증: (A) 제조·서비스업 독립 재현 (B) 시간 선후 반증 (C) 잔여 의심들

A. 같은 조사·같은 문항·다른 산업 20,000?개 사업장에서 인증 효과가 재현되는가
   재현되면: 건설업 결과가 우연/포킹패스가 아니라는 최강 증거
B. 건설업에 2020년 재해 문항(Q27_1)이 있으면:
   - 인증 → 2020 재해 (시간상 앞선 결과와의 연관 = 선택/지속 교란 점검)
   - 인증 → 2021 재해 | 2020 재해 통제 (역인과 차단)
C. 사망만(은폐 불가) 방향 / 안전인력 '밀도' 재검
"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"; BASE = HERE.parent.parent
DL = Path(r"C:\Users\8268g\Downloads\[CSV] 제10차 산업안전보건_실태조사_제공용(230824) (1)")
REPORT = OUT / "r21_report.txt"; log = []
def P(s=""):
    print(s, flush=True); log.append(str(s)); REPORT.write_text("\n".join(log), encoding="utf-8")

def rd(p):
    for enc in ("cp949", "utf-8-sig", "euc-kr"):
        try: return pd.read_csv(p, encoding=enc, low_memory=False)
        except Exception: continue
    raise RuntimeError(p)

def num(s): return pd.to_numeric(s, errors="coerce")

def show(m, v, nm, n):
    b, se, p = m.params[v], m.bse[v], m.pvalues[v]
    st = "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else "†" if p<.10 else ""
    P(f"    {nm:<40} IRR {np.exp(b):.3f} [{np.exp(b-1.96*se):.3f}, {np.exp(b+1.96*se):.3f}]  p={p:.4f}{st}  n={n}")

def z(X): return (X - X.mean()) / X.std(ddof=0)

# ═══════════ A. 제조·서비스업 재현 ═══════════
P("=" * 90); P("A. 독립 재현 — 제조업·서비스업 (같은 조사, 다른 산업)"); P("=" * 90)

frames = []
for fn, ind in [("제10차 산업안전보건 실태조사_raw data_제조업_230824.csv", "제조"),
                ("제10차 산업안전보건 실태조사_raw data_서비스업_230824.csv", "서비스")]:
    t = rd(DL / fn); t["_industry"] = ind; frames.append(t)
mf = pd.concat(frames, ignore_index=True)
P(f"\n  원자료: 제조 {len(frames[0])} + 서비스 {len(frames[1])} = {len(mf)}")

mf["y21"] = num(mf.Q27_3_1).fillna(0) + num(mf.Q27_3_2).fillna(0) + num(mf.Q27_3_3).fillna(0)
allnan = mf[["Q27_3_1", "Q27_3_2", "Q27_3_3"]].apply(num).isna().all(axis=1)
mf["N"] = num(mf.Q1_1).replace([99999, 999], np.nan)
mf["cert"] = ((num(mf.Q13_1) == 1) | (num(mf.Q13_2) == 1)).astype(int)
mf["kosha_only"] = ((num(mf.Q13_1) == 1) & (num(mf.Q13_2) != 1)).astype(int)
mf["iso_only"] = ((num(mf.Q13_1) != 1) & (num(mf.Q13_2) == 1)).astype(int)
mf["both"] = ((num(mf.Q13_1) == 1) & (num(mf.Q13_2) == 1)).astype(int)
q14 = [c for c in mf.columns if c.startswith("Q14_") and c.count("_") == 1]
Hm = mf[q14].apply(num).replace(999, np.nan); Hm = Hm.where((Hm >= 1) & (Hm <= 5))
mf["hazard"] = Hm.mean(axis=1)
mf["paperwork"] = num(mf.Q15)          # 1 없음 / 2 비정기 / 3 정기 (건설업 Q14와 동일 워딩)
mf["WT"] = num(mf.WT2)

keep = (~allnan) & mf.N.notna() & (mf.N > 0) & (mf.y21 <= mf.N) & mf.WT.notna()
mf = mf.loc[keep].reset_index(drop=True)
P(f"  정제 후: {len(mf)}  (재해자 {int(mf.y21.sum())}명 / 종사자 {int(mf.N.sum())}명, 재해율 {mf.y21.sum()/mf.N.sum()*100:.3f}%)")
P(f"  인증 보유: {int(mf.cert.sum())} ({mf.cert.mean()*100:.1f}%)  [KOSHA만 {int(mf.kosha_only.sum())} / ISO만 {int(mf.iso_only.sum())} / 둘다 {int(mf.both.sum())}]")

sz = pd.get_dummies(num(mf.SQ3), prefix="규모", dtype=int).iloc[:, 1:]
rg = pd.get_dummies(num(mf.SQ5), prefix="지역", dtype=int).iloc[:, 1:] if "SQ5" in mf.columns else pd.DataFrame(index=mf.index)
ind = pd.get_dummies(mf._industry, prefix="산업", dtype=int).iloc[:, 1:]
C = pd.concat([sz, rg, ind], axis=1)
OFFm = np.log(mf.N.values)

def nbm(cols_extra, target, df_=None):
    df_ = mf if df_ is None else df_
    Xd = pd.concat([df_[cols_extra], C.loc[df_.index]], axis=1).astype(float)
    Xd = Xd.loc[:, Xd.std() > 0]
    X = sm.add_constant(z(Xd), has_constant="add")
    m = sm.GLM(df_.y21, X, family=sm.families.NegativeBinomial(alpha=1.0),
               offset=np.log(df_.N.values), var_weights=df_.WT.values).fit(scale="X2")
    return m, len(df_)

P("\n  [A1] 인증 → 재해율")
m, n = nbm(["cert"], "cert"); show(m, "cert", "① 규모·지역·산업 보정", n)
m, n = nbm(["cert", "hazard"], "cert"); show(m, "cert", "② + 위험인식", n)

P("\n  [A2] 인증 종류 분해 (건설업의 ISO-주도 패턴 재현?)")
m, n = nbm(["kosha_only", "iso_only", "both"], "kosha_only")
for v in ["kosha_only", "iso_only", "both"]:
    show(m, v, f"  {v}", n)

P("\n  [A3] 위험인식 → 재해율 (건설업의 음(−) 방향 재현?)")
m, n = nbm(["hazard"], "hazard"); show(m, "hazard", "위험인식 지수", n)

P("\n  [A4] 문서작업(위험성평가) → 재해율 (건설업의 무관 재현?)")
mf["pw_lin"] = mf.paperwork.where(mf.paperwork.isin([1, 2, 3]))
sub = mf.dropna(subset=["pw_lin"])
m, n = nbm(["pw_lin"], "pw_lin", sub); show(m, "pw_lin", "문서작업 (선형 1~3)", n)

P("\n  [A5] 산업별 분리")
for indus in ("제조", "서비스"):
    s = mf[mf._industry == indus]
    m, n = nbm(["cert", "hazard"], "cert", s); show(m, "cert", f"  {indus}업 인증", n)

# ═══════════ B. 건설업 시간 선후 반증 ═══════════
P("\n" + "=" * 90); P("B. 건설업 — 2020년 재해 문항으로 시간 선후 점검"); P("=" * 90)
cst = rd(BASE / "data" / "raw_2021.csv")
has20 = all(c in cst.columns for c in ["Q27_1_1", "Q27_1_2", "Q27_1_3"])
P(f"\n  건설업 원자료에 2020년 사고 문항(Q27_1_*) 존재: {has20}")
if has20:
    r = cst.loc[~(num(cst.Q27_3_1).isna() & num(cst.Q27_3_2).isna() & num(cst.Q27_3_3).isna())]
    r = r.loc[num(r.Q27_3_3) != 30]; r = r.loc[num(r.Q6) != 9]
    r = r.loc[~(num(r.Q10).isin([4, 9]) | (num(r.Q10_1) == 9))]
    r = r.loc[r.Q14.notna()]; r = r.loc[num(r.Q9) != 9]
    r = r.loc[~(r[["Q4_1", "Q4_2", "Q4_3", "Q4_4"]].apply(num) == 99999).any(axis=1)].reset_index(drop=True)
    r["y21"] = num(r.Q27_3_1).fillna(0) + num(r.Q27_3_2).fillna(0) + num(r.Q27_3_3).fillna(0)
    r["y20"] = num(r.Q27_1_1).fillna(0) + num(r.Q27_1_2).fillna(0) + num(r.Q27_1_3).fillna(0)
    y20nan = r[["Q27_1_1", "Q27_1_2", "Q27_1_3"]].apply(num).isna().all(axis=1)
    P(f"  2020 응답 가능 사업장: {int((~y20nan).sum())}/{len(r)}  (2020 재해 합 {int(r.y20.sum())}건)")
    r["N"] = num(r.Q4_1); r["cert"] = ((num(r.Q12_1) == 1) | (num(r.Q12_2) == 1)).astype(int)
    r["WT"] = num(r.WT2)
    szc = pd.get_dummies(num(r.SQ2).map({1:1,2:2,3:3,4:3}), prefix="규모", dtype=int).iloc[:, 1:]
    prc = pd.get_dummies(num(r.Q1_5), prefix="공정", dtype=int).iloc[:, 1:]
    rgc = pd.get_dummies(num(r.SQ3), prefix="지역", dtype=int).iloc[:, 1:]
    Cc = pd.concat([szc, prc, rgc], axis=1)
    sub2 = r.loc[~y20nan].copy()
    def nbc(extra, target, dv, df_):
        Xd = pd.concat([df_[extra], Cc.loc[df_.index]], axis=1).astype(float)
        Xd = Xd.loc[:, Xd.std() > 0]
        X = sm.add_constant(z(Xd), has_constant="add")
        m = sm.GLM(df_[dv], X, family=sm.families.NegativeBinomial(alpha=1.0),
                   offset=np.log(df_.N.values), var_weights=df_.WT.values).fit(scale="X2")
        return m, len(df_)
    P("\n  [B1] 인증 → 2020년 재해율 (작년 결과와의 연관 = 선택 점검)")
    m, n = nbc(["cert"], "cert", "y20", sub2); show(m, "cert", "인증 → 2020 재해", n)
    P("\n  [B2] 인증 → 2021년 재해율, 2020년 재해 통제 (역인과 차단)")
    sub2["y20z"] = np.log1p(sub2.y20 / sub2.N)
    m, n = nbc(["cert", "y20z"], "cert", "y21", sub2); show(m, "cert", "인증 → 2021 | 2020 통제", n)
    m, n = nbc(["cert", "y20z"], "y20z", "y21", sub2); show(m, "y20z", "  └ 2020 재해율 (지속성)", n)
else:
    P("  → 없음. 반증 불가 (한계로 기술)")

# ═══════════ C. 잔여 의심 ═══════════
P("\n" + "=" * 90); P("C. 잔여 의심"); P("=" * 90)
o = pd.read_csv(OUT / "reanalysis_data.csv", encoding="utf-8-sig")
r2 = cst.loc[~(num(cst.Q27_3_1).isna() & num(cst.Q27_3_2).isna() & num(cst.Q27_3_3).isna())]
r2 = r2.loc[num(r2.Q27_3_3) != 30]; r2 = r2.loc[num(r2.Q6) != 9]
r2 = r2.loc[~(num(r2.Q10).isin([4, 9]) | (num(r2.Q10_1) == 9))]
r2 = r2.loc[r2.Q14.notna()]; r2 = r2.loc[num(r2.Q9) != 9]
r2 = r2.loc[~(r2[["Q4_1","Q4_2","Q4_3","Q4_4"]].apply(num) == 99999).any(axis=1)].reset_index(drop=True)
o = o.copy()
o["사망"] = num(r2.Q27_3_3).fillna(0).values
o["중대"] = (num(r2.Q27_3_2).fillna(0) + num(r2.Q27_3_3).fillna(0)).values
o["WT"] = num(r2.WT2).values
o["직원밀도"] = (num(r2.Q6_1).replace(999, np.nan) / num(r2.Q4_1)).values
szo = pd.get_dummies(o.공사규모, prefix="규모", dtype=int).iloc[:, 1:]
pro = pd.get_dummies(o.기성공정률, prefix="공정", dtype=int).iloc[:, 1:]
rgo = pd.get_dummies(o.지역, prefix="지역", dtype=int).iloc[:, 1:]
Co = pd.concat([szo, pro, rgo], axis=1)
P("\n  [C1] 인증 → 사망만 (17건, 은폐 불가능한 결과) — 방향 확인용")
Xd = pd.concat([o[["인증보유"]], Co], axis=1).astype(float)
X = sm.add_constant(z(Xd.loc[:, Xd.std() > 0]), has_constant="add")
m = sm.GLM(o.사망, X, family=sm.families.NegativeBinomial(alpha=1.0),
           offset=np.log(o.종사자수.values), var_weights=o.WT.values).fit(scale="X2")
show(m, "인증보유", "인증 → 사망 (검정력 없음, 방향만)", len(o))
P("\n  [C2] 안전인력 '밀도'(직원수/종사자수) 재검 — 규모 교란 재점검")
s3 = o.dropna(subset=["직원밀도"])
Xd = pd.concat([np.log1p(s3[["직원밀도"]] * 100), Co.loc[s3.index]], axis=1).astype(float)
X = sm.add_constant(z(Xd.loc[:, Xd.std() > 0]), has_constant="add")
m = sm.GLM(s3.사고건수 if "사고건수" in s3 else (num(r2.loc[s3.index, "Q27_3_1"]).fillna(0)+num(r2.loc[s3.index,"Q27_3_2"]).fillna(0)+num(r2.loc[s3.index,"Q27_3_3"]).fillna(0)),
           X, family=sm.families.NegativeBinomial(alpha=1.0),
           offset=np.log(s3.종사자수.values), var_weights=s3.WT.values).fit(scale="X2")
show(m, "직원밀도", "안전인력 밀도 (log, per 100인)", len(s3))
P("\n✓ 저장: " + str(REPORT))
