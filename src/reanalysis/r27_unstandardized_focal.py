# -*- coding: utf-8 -*-
"""r27 — 초점 변수 원척도 재적합 (리뷰어 점검에서 발견된 표준화 문제 교정)

발견: r10/r21/r24/r25의 nb()가 이진·순서 초점 변수까지 z-표준화 → 공표 IRR은
'1SD당'이지 '보유 대 미보유'가 아님. p값·방향은 스케일 불변이므로 유의성 결론은
전부 유지되지만, 크기 서술("15% 낮다")을 위해 원척도 재적합이 필요.

재계산 (모두 GLM NB alpha=1, scale='X2', offset log N, var_weights WT2, 변수 원척도):
  [1] 전체 상호조정 모형 → PUB_T2v2 (Table 2 교체)
  [2] 인증 집중 모형 (주 분석)
  [3] 전체 모형 시도 클러스터 SE
  [4] 인증 분해 + ISO-KOSHA Wald 대비 + 용량(개수)
  [5] 2개년 결과 / 전년도(2020) 통제
  [6] 위원회 집중 모형 (음성 대조 상대역)
  [7] 홀드아웃 (제조·서비스, r25 [A]와 동일 자료·사양, cert 원척도) + 역분산 통합
  [8] E-value 재계산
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
REPORT = OUT / "r27_report.txt"; log = []
def P(s=""):
    print(s, flush=True); log.append(str(s)); REPORT.write_text("\n".join(log), encoding="utf-8")
def rd(p):
    for enc in ("cp949", "utf-8-sig"):
        try: return pd.read_csv(p, encoding=enc, low_memory=False)
        except Exception: continue
def num(s): return pd.to_numeric(s, errors="coerce")

# ── 건설업 자료 (r25 [D]와 동일) ──
raw = rd(BASE / "data" / "raw_2021.csv")
o = pd.read_csv(OUT / "reanalysis_data.csv", encoding="utf-8-sig")
r = raw.loc[~(num(raw.Q27_3_1).isna() & num(raw.Q27_3_2).isna() & num(raw.Q27_3_3).isna())]
r = r.loc[num(r.Q27_3_3) != 30]; r = r.loc[num(r.Q6) != 9]
r = r.loc[~(num(r.Q10).isin([4, 9]) | (num(r.Q10_1) == 9))]
r = r.loc[r.Q14.notna()]; r = r.loc[num(r.Q9) != 9]
r = r.loc[~(r[["Q4_1","Q4_2","Q4_3","Q4_4"]].apply(num) == 99999).any(axis=1)].reset_index(drop=True)
o = o.copy()
o["y21"] = (num(r.Q27_3_1).fillna(0) + num(r.Q27_3_2).fillna(0) + num(r.Q27_3_3).fillna(0)).values
o["y20"] = (num(r.Q27_1_1).fillna(0) + num(r.Q27_1_2).fillna(0) + num(r.Q27_1_3).fillna(0)).values
o["WT"] = num(r.WT2).values
o["KOSHA_MS"] = (num(r.Q12_1) == 1).astype(int).values
o["ISO45001"] = (num(r.Q12_2) == 1).astype(int).values
q13 = [c for c in r.columns if c.startswith("Q13_")]
Hc = r[q13].apply(num).replace(999, np.nan); o["hz"] = Hc.where((Hc>=1)&(Hc<=5)).mean(axis=1).values
BASEL = {"공사규모": 2, "발주처": 2, "기성공정률": 3, "공사종류": 7}
parts = [pd.get_dummies(o[c], prefix=c, dtype=int).drop(columns=[f"{c}_{b}"], errors="ignore") for c, b in BASEL.items()]
parts.append(pd.get_dummies(o["지역"], prefix="지역", dtype=int).drop(columns=["지역_1"], errors="ignore"))
Cc = pd.concat(parts, axis=1); Cc = Cc.loc[:, ~Cc.columns.duplicated()]
dC = pd.concat([o, Cc], axis=1); dC = dC.loc[:, ~dC.columns.duplicated()]
VA = ["안전조직수준","위원회수준","인증보유"]; VB = ["위험성평가수준","교육훈련도움","정리정돈상태","작업중지권","작업반장기여"]
VM = ["전문지도","고용노동부감독","안전보건공단지원"]
CTRL = list(Cc.columns) + ["외국인비율", "hz"]

def nbraw(df, cols, dv="y21", off=None, w=None, cov=None, groups=None):
    cols = [c for c in dict.fromkeys(cols) if df[c].astype(float).std() > 0]
    df = df.dropna(subset=cols + [dv])
    cols = [c for c in cols if df[c].astype(float).std() > 0]
    X = sm.add_constant(df[cols].astype(float), has_constant="add")   # ★ 원척도
    kw = dict(cov_type="cluster", cov_kwds={"groups": groups[df.index] if hasattr(groups,'__len__') else groups}) if cov=="cluster" else {}
    m = sm.GLM(df[dv], X, family=sm.families.NegativeBinomial(alpha=1.0),
               offset=np.log(df.종사자수.values) if off is None else off[df.index] if hasattr(off,'__len__') else off,
               var_weights=df.WT.values if w is None else w).fit(scale="X2", **kw)
    return m, df

def line(m, v, tag=""):
    b, se, p = m.params[v], m.bse[v], m.pvalues[v]
    st = "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else "†" if p<.10 else ""
    P(f"    {tag or v:<30} IRR {np.exp(b):>6.3f} [{np.exp(b-1.96*se):.3f}, {np.exp(b+1.96*se):.3f}]  p={p:.4f}{st}")
    return np.exp(b), np.exp(b-1.96*se), np.exp(b+1.96*se), p

P("="*92); P("r27 — 초점 변수 원척도 재적합 (스케일 교정)"); P("="*92)

# [1] 전체 상호조정
P("\n[1] 전체 상호조정 모형 (Table 2 교체용, 원척도)")
FULL = VA + VB + VM + ["외국인비율", "hz"]
m1, df1 = nbraw(dC, FULL + list(Cc.columns))
rows = []
for v in FULL:
    b, se, p = m1.params[v], m1.bse[v], m1.pvalues[v]
    rows.append({"variable": v, "IRR": round(np.exp(b),3), "CI_low": round(np.exp(b-1.96*se),3),
                 "CI_high": round(np.exp(b+1.96*se),3), "p": round(p,4)})
    line(m1, v)
pd.DataFrame(rows).to_csv(OUT/"PUB_T2v2_unstandardized.csv", index=False, encoding="utf-8-sig")
P(f"    n={len(df1)}  → PUB_T2v2_unstandardized.csv 저장 (통제·지역 더미는 별도)")

# [2] 인증 집중 모형
P("\n[2] 인증 집중 모형 (주 분석: 인증 + 현장통제 + 지역 + hz)")
m2, _ = nbraw(dC, ["인증보유"] + CTRL)
cert_focus = line(m2, "인증보유", "인증(집중, 주 분석)")

# [3] 클러스터 SE
P("\n[3] 전체 모형 + 시도 클러스터 SE")
m3, df3 = nbraw(dC, FULL + list(Cc.columns), cov="cluster", groups=dC.지역.values)
line(m3, "인증보유", "인증(전체, 클러스터 SE)")

# [4] 분해 + 대비 + 용량
P("\n[4] 인증 분해 (원척도) + ISO-KOSHA Wald 대비")
d2 = dC.copy()
d2["KOSHA_only"] = ((o.KOSHA_MS==1)&(o.ISO45001==0)).astype(int)
d2["ISO_only"] = ((o.KOSHA_MS==0)&(o.ISO45001==1)).astype(int)
d2["Both"] = ((o.KOSHA_MS==1)&(o.ISO45001==1)).astype(int)
m4, df4 = nbraw(d2, ["KOSHA_only","ISO_only","Both"] + CTRL)
dec = {}
for v in ["KOSHA_only","ISO_only","Both"]:
    dec[v] = line(m4, v)
V = m4.cov_params()
bdiff = m4.params["ISO_only"] - m4.params["KOSHA_only"]
vdiff = V.loc["ISO_only","ISO_only"] + V.loc["KOSHA_only","KOSHA_only"] - 2*V.loc["ISO_only","KOSHA_only"]
zst = bdiff/np.sqrt(vdiff); pdiff = 2*stats.norm.sf(abs(zst))
P(f"    ISO_only vs KOSHA_only 대비: 비율비 {np.exp(bdiff):.3f}, z={zst:.2f}, p={pdiff:.4f}")
bdiff2 = m4.params["Both"] - m4.params["KOSHA_only"]
vdiff2 = V.loc["Both","Both"] + V.loc["KOSHA_only","KOSHA_only"] - 2*V.loc["Both","KOSHA_only"]
P(f"    Both vs KOSHA_only 대비:     비율비 {np.exp(bdiff2):.3f}, z={bdiff2/np.sqrt(vdiff2):.2f}, p={2*stats.norm.sf(abs(bdiff2/np.sqrt(vdiff2))):.4f}")
d2["ncert"] = o.KOSHA_MS + o.ISO45001
m4b, _ = nbraw(d2, ["ncert"] + CTRL)
line(m4b, "ncert", "인증 개수 (0/1/2, 용량)")

# [5] 2개년 / 전년도 통제
P("\n[5] 시간 민감도")
d5 = dC.copy(); d5["y2yr"] = o.y21 + o.y20
m5, df5 = nbraw(d5, ["인증보유"] + CTRL, dv="y2yr", off=np.log(2*d5.종사자수.values))
line(m5, "인증보유", "2개년(2020+2021) 합산")
d5["y20z"] = np.log1p(d5.y20/d5.종사자수)
m5b, df5b = nbraw(d5, ["인증보유","y20z"] + CTRL)
line(m5b, "인증보유", "2021 | 2020 재해율 통제"); P(f"      n={len(df5b)}")

# [6] 위원회 집중 (음성 대조 상대역)
P("\n[6] 위원회 집중 모형 (음성 대조)")
m6, _ = nbraw(dC, ["위원회수준"] + CTRL)
line(m6, "위원회수준", "위원회(집중)")

# [7] 홀드아웃 (r25 [A] 자료·사양, cert 원척도)
P("\n[7] 홀드아웃 — 제조·서비스 (원척도)")
frames = []
for fn, ind in [("제10차 산업안전보건 실태조사_raw data_제조업_230824.csv","제조"),
                ("제10차 산업안전보건 실태조사_raw data_서비스업_230824.csv","서비스")]:
    t = rd(DL/fn); t["_ind"]=ind; frames.append(t)
mf = pd.concat(frames, ignore_index=True)
m2h = pd.DataFrame()
m2h["y21"] = num(mf.Q27_3_1).fillna(0)+num(mf.Q27_3_2).fillna(0)+num(mf.Q27_3_3).fillna(0)
allnan = mf[["Q27_3_1","Q27_3_2","Q27_3_3"]].apply(num).isna().all(axis=1)
m2h["종사자수"] = num(mf.Q1_1).replace([99999,999], np.nan)
m2h["cert"] = ((num(mf.Q13_1)==1)|(num(mf.Q13_2)==1)).astype(int)
q14 = [c for c in mf.columns if c.startswith("Q14_") and c.count("_")==1]
H = mf[q14].apply(num).replace(999,np.nan); m2h["hz"] = H.where((H>=1)&(H<=5)).mean(axis=1)
m2h["WT"] = num(mf.WT2); m2h["SQ3"]=num(mf.SQ3); m2h["SQ5"]=num(mf.get("SQ5",1)); m2h["_ind"]=mf._ind.values
ok = (~allnan)&m2h.종사자수.notna()&(m2h.종사자수>0)&(m2h.y21<=m2h.종사자수)&m2h.WT.notna()
m2h = m2h.loc[ok].reset_index(drop=True)
sz = pd.get_dummies(m2h.SQ3,prefix="sz",dtype=int).iloc[:,1:]
rg = pd.get_dummies(m2h.SQ5,prefix="rg",dtype=int).iloc[:,1:]
ind_d = pd.get_dummies(m2h._ind,prefix="ind",dtype=int).iloc[:,1:]
dM = pd.concat([m2h,sz,rg,ind_d],axis=1)
BASEC = list(sz.columns)+list(rg.columns)+list(ind_d.columns)+["hz"]
res_sector = {}
mh, dfh = nbraw(dM, ["cert"]+BASEC)
res_sector["pooledHO"] = line(mh, "cert", f"홀드아웃 통합 (n={len(dfh)})")
for ind in ["제조","서비스"]:
    sub = dM[dM._ind==ind].copy()
    msub, dfs = nbraw(sub, ["cert"]+[c for c in BASEC if not c.startswith("ind_")])
    res_sector[ind] = line(msub, "cert", f"{ind} (n={len(dfs)})")

# 역분산 통합 (건설 집중 + 제조 + 서비스)
P("\n    3부문 역분산 통합 (원척도)")
def bse_of(m, v): return m.params[v], m.bse[v]
ests = [bse_of(m2,"인증보유")]
for ind in ["제조","서비스"]:
    sub = dM[dM._ind==ind].copy()
    msub, _ = nbraw(sub, ["cert"]+[c for c in BASEC if not c.startswith("ind_")])
    ests.append(bse_of(msub,"cert"))
bs = np.array([e[0] for e in ests]); ses = np.array([e[1] for e in ests]); wv = 1/ses**2
bp = (bs*wv).sum()/wv.sum(); sep = np.sqrt(1/wv.sum())
Q = float((wv*(bs-bp)**2).sum()); I2 = max(0,(Q-2)/Q)*100 if Q>0 else 0
P(f"    통합 IRR {np.exp(bp):.3f} [{np.exp(bp-1.96*sep):.3f}, {np.exp(bp+1.96*sep):.3f}]  "
  f"p={2*stats.norm.sf(abs(bp/sep)):.4f}  Q={Q:.2f}, I2={I2:.0f}%")
# 홀드아웃 2부문만 통합
bs2 = bs[1:]; ses2 = ses[1:]; wv2 = 1/ses2**2
bp2 = (bs2*wv2).sum()/wv2.sum(); sep2 = np.sqrt(1/wv2.sum())
P(f"    홀드아웃(제조+서비스) 통합 IRR {np.exp(bp2):.3f} "
  f"[{np.exp(bp2-1.96*sep2):.3f}, {np.exp(bp2+1.96*sep2):.3f}]  p={2*stats.norm.sf(abs(bp2/sep2)):.4f}")

# [8] E-value (집중 모형 기준)
P("\n[8] E-value 재계산 (집중 모형)")
rr = 1/cert_focus[0]; ub = 1/cert_focus[2]   # 보호효과 → 역수로
ev = rr + np.sqrt(rr*(rr-1))
evc = ub + np.sqrt(ub*(ub-1)) if ub > 1 else 1.0
P(f"    점추정 E-value = {ev:.2f} / CI 경계 E-value = {evc:.2f}")

P("\n완료. 유의성(p)은 표준화판과 동일해야 하며, IRR 크기만 '보유 대 미보유' 해석으로 갱신됨.")
