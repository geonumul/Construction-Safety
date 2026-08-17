# -*- coding: utf-8 -*-
"""r28 — 스케일 교정 전파 잔여분 (2차 모의 심사에서 발견)

r27이 교정하지 못한 4.1·4.4절 수치들의 원척도 재계산:
  [1] 이진 로지스틱 인증 OR (관행 재현 절)
  [2] 정리정돈 ≤3 감쇠 사슬 (노출만 → +현장통제 → +관리변수)
  [3] 감독 원시/보정 기울기
  [4] 홀드아웃 문서작업 (pw 1~3 선형, r21 코딩 동일)
  [5] MDE 재시뮬레이션 — 상호작용을 원척도 곱(0/1)으로 주입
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
REPORT = OUT / "r28_report.txt"; log = []
def P(s=""):
    print(s, flush=True); log.append(str(s)); REPORT.write_text("\n".join(log), encoding="utf-8")
def rd(p):
    for enc in ("cp949", "utf-8-sig"):
        try: return pd.read_csv(p, encoding=enc, low_memory=False)
        except Exception: continue
def num(s): return pd.to_numeric(s, errors="coerce")

# ── 건설업 자료 (r27과 동일) ──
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
BASEL = {"공사규모": 2, "발주처": 2, "기성공정률": 3, "공사종류": 7}
parts = [pd.get_dummies(o[c], prefix=c, dtype=int).drop(columns=[f"{c}_{b}"], errors="ignore") for c, b in BASEL.items()]
parts.append(pd.get_dummies(o["지역"], prefix="지역", dtype=int).drop(columns=["지역_1"], errors="ignore"))
Cc = pd.concat(parts, axis=1); Cc = Cc.loc[:, ~Cc.columns.duplicated()]
dC = pd.concat([o, Cc], axis=1); dC = dC.loc[:, ~dC.columns.duplicated()]
VA = ["안전조직수준","위원회수준","인증보유"]; VB = ["위험성평가수준","교육훈련도움","정리정돈상태","작업중지권","작업반장기여"]
VM = ["전문지도","고용노동부감독","안전보건공단지원"]
SITE = list(Cc.columns) + ["외국인비율", "hz"]
OFFC = np.log(o.종사자수.values)

def nbraw(df, cols, dv="y21"):
    cols = [c for c in dict.fromkeys(cols) if df[c].astype(float).std() > 0]
    X = sm.add_constant(df[cols].astype(float), has_constant="add")
    return sm.GLM(df[dv], X, family=sm.families.NegativeBinomial(alpha=1.0),
                  offset=np.log(df.종사자수.values), var_weights=df.WT.values).fit(scale="X2")
def line(m, v, tag):
    b, se, p = m.params[v], m.bse[v], m.pvalues[v]
    P(f"    {tag:<38} IRR {np.exp(b):>6.3f} [{np.exp(b-1.96*se):.3f}, {np.exp(b+1.96*se):.3f}]  p={p:.4f}")

P("="*90); P("r28 — 스케일 교정 전파 잔여분"); P("="*90)

# [1] 이진 로지스틱
P("\n[1] 이진 로지스틱 (관행 재현), 원척도, 전체 통제")
ybin = (o.y21 > 0).astype(int)
X1 = sm.add_constant(dC[VA+VB+VM+SITE].astype(float), has_constant="add")
mlog = sm.GLM(ybin, X1, family=sm.families.Binomial(), var_weights=o.WT.values).fit(scale="X2")
b, se, p = mlog.params["인증보유"], mlog.bse["인증보유"], mlog.pvalues["인증보유"]
P(f"    인증 OR {np.exp(b):.3f} [{np.exp(b-1.96*se):.3f}, {np.exp(b+1.96*se):.3f}]  p={p:.4f}")

# [2] 정리정돈 감쇠 사슬
P("\n[2] 정리정돈 ≤3 감쇠 사슬 (원척도)")
dC["정돈low"] = (o.정리정돈상태 <= 3).astype(int)
line(nbraw(dC, ["정돈low"]), "정돈low", "(a) 노출만")
line(nbraw(dC, ["정돈low"] + SITE), "정돈low", "(b) + 현장통제·지역·hz")
line(nbraw(dC, ["정돈low"] + SITE + [v for v in VA+VB+VM if v != "정리정돈상태"]), "정돈low", "(c) + 관리 변수 전부")

# [3] 감독 기울기
P("\n[3] 고용노동부감독 기울기 (원척도)")
line(nbraw(dC, ["고용노동부감독"]), "고용노동부감독", "(a) 노출만 (원시)")
line(nbraw(dC, ["고용노동부감독"] + SITE), "고용노동부감독", "(b) + 현장통제·지역·hz")

# [4] 홀드아웃 문서작업 (r21 pw_lin 코딩)
P("\n[4] 홀드아웃 문서작업 (pw 1~3 선형, 원척도)")
frames = []
for fn, ind in [("제10차 산업안전보건 실태조사_raw data_제조업_230824.csv","제조"),
                ("제10차 산업안전보건 실태조사_raw data_서비스업_230824.csv","서비스")]:
    t = rd(DL/fn); t["_ind"]=ind; frames.append(t)
mf = pd.concat(frames, ignore_index=True)
m2h = pd.DataFrame()
m2h["y21"] = num(mf.Q27_3_1).fillna(0)+num(mf.Q27_3_2).fillna(0)+num(mf.Q27_3_3).fillna(0)
allnan = mf[["Q27_3_1","Q27_3_2","Q27_3_3"]].apply(num).isna().all(axis=1)
m2h["종사자수"] = num(mf.Q1_1).replace([99999,999], np.nan)
q14 = [c for c in mf.columns if c.startswith("Q14_") and c.count("_")==1]
H = mf[q14].apply(num).replace(999,np.nan); m2h["hz"] = H.where((H>=1)&(H<=5)).mean(axis=1)
m2h["WT"] = num(mf.WT2); m2h["SQ3"]=num(mf.SQ3); m2h["SQ5"]=num(mf.get("SQ5",1)); m2h["_ind"]=mf._ind.values
m2h["pw_lin"] = num(mf.Q15).where(num(mf.Q15).isin([1,2,3]))
ok = (~allnan)&m2h.종사자수.notna()&(m2h.종사자수>0)&(m2h.y21<=m2h.종사자수)&m2h.WT.notna()&m2h.pw_lin.notna()
m2h = m2h.loc[ok].reset_index(drop=True)
sz = pd.get_dummies(m2h.SQ3,prefix="sz",dtype=int).iloc[:,1:]
rg = pd.get_dummies(m2h.SQ5,prefix="rg",dtype=int).iloc[:,1:]
ind_d = pd.get_dummies(m2h._ind,prefix="ind",dtype=int).iloc[:,1:]
dM = pd.concat([m2h,sz,rg,ind_d],axis=1)
BASEC = list(sz.columns)+list(rg.columns)+list(ind_d.columns)+["hz"]
cols = [c for c in ["pw_lin"]+BASEC if dM[c].astype(float).std()>0]
X4 = sm.add_constant(dM[cols].astype(float), has_constant="add")
m4 = sm.GLM(dM.y21, X4, family=sm.families.NegativeBinomial(alpha=1.0),
            offset=np.log(dM.종사자수.values), var_weights=dM.WT.values).fit(scale="X2")
b, se, p = m4.params["pw_lin"], m4.bse["pw_lin"], m4.pvalues["pw_lin"]
P(f"    pw 선형(1~3)  IRR {np.exp(b):.3f} [{np.exp(b-1.96*se):.3f}, {np.exp(b+1.96*se):.3f}]  p={p:.4f}  n={len(dM)}")

# [5] MDE 재시뮬레이션 (원척도 곱)
P("\n[5] MDE 재시뮬레이션 — 인증×감독 원척도 곱(0/1) 주입, NB(alpha=1), NSIM=300")
COLS = SITE + VA + VB + VM
Xm = sm.add_constant(dC[COLS].astype(float), has_constant="add")
W = o.WT.values; Y = o.y21.values.astype(float)
m0 = sm.GLM(Y, Xm, family=sm.families.NegativeBinomial(alpha=1.0), offset=OFFC, var_weights=W).fit(scale="X2")
eta0 = (Xm.values.astype(float) @ m0.params.values) + OFFC
inter = (o.인증보유.values * o.고용노동부감독.values).astype(float)
Xi = sm.add_constant(pd.concat([dC[COLS].astype(float),
                                pd.Series(inter, name="inter")], axis=1), has_constant="add")
rng = np.random.default_rng(42); NSIM = 300
P(f"    {'beta':>6} {'IRR':>6} {'검정력':>7}")
mde = None
for beta in [0.15, 0.25, 0.35, 0.45, 0.55]:
    mu = np.exp(eta0 + beta * inter)
    rej = 0
    for _ in range(NSIM):
        lam = rng.gamma(shape=1.0, scale=mu)      # NB(alpha=1) = Poisson-Gamma
        ysim = rng.poisson(lam)
        try:
            ms = sm.GLM(ysim, Xi, family=sm.families.NegativeBinomial(alpha=1.0),
                        offset=OFFC, var_weights=W).fit(scale="X2")
            if ms.pvalues["inter"] < 0.05: rej += 1
        except Exception: pass
    pw_ = rej/NSIM
    P(f"    {beta:>6.2f} {np.exp(beta):>6.3f} {pw_:>7.1%}")
    if mde is None and pw_ >= 0.80: mde = np.exp(beta)
P(f"    → 80% 검정력 도달 최소 상호작용 IRR ≈ {mde if mde else '>1.73'}")
P("\n완료.")
