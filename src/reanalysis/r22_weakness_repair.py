# -*- coding: utf-8 -*-
"""r22 — 5대 약점 정조준 보강

약점2·4 (효과 아슬 + 재현 절반) → [A] 3개 산업 내부 메타분석 (고정+랜덤, Q, I²)
약점2                        → [B] 베이지안 재분석 (회의적 사전분포 포함, P(IRR<1))
약점3 (인과 미해결)            → [C] 업무상 질병 대조 (negative-control 성격)
약점1 (신규성)                → [D] 발생/강도 마진 분해 + 인증×위험·인증×외국인
약점5 (귀무 투성이)            → [E] 조절효과 귀무의 베이즈 인수 (BIC 근사)
보너스                       → [F] 제조·서비스에 전년도 통제 적용 (재현 강화 시도)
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
REPORT = OUT / "r22_report.txt"; log = []
def P(s=""):
    print(s, flush=True); log.append(str(s)); REPORT.write_text("\n".join(log), encoding="utf-8")

def rd(p):
    for enc in ("cp949", "utf-8-sig"):
        try: return pd.read_csv(p, encoding=enc, low_memory=False)
        except Exception: continue
def num(s): return pd.to_numeric(s, errors="coerce")
def z(X): return (X - X.mean()) / X.std(ddof=0)

# ═════════ 건설업 준비 ═════════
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
has_dis = all(c in r.columns for c in ["Q27_4_1"]) or all(c in r.columns for c in ["Q27_2_1"])
o["disease"] = (num(r.get("Q27_4_1", r.get("Q27_2_1"))).fillna(0)
                + num(r.get("Q27_4_2", r.get("Q27_2_2"))).fillna(0)
                + num(r.get("Q27_4_3", r.get("Q27_2_3"))).fillna(0)).values if \
               ("Q27_4_1" in r.columns or "Q27_2_1" in r.columns) else np.nan
o["WT"] = num(r.WT2).values
q13 = [c for c in r.columns if c.startswith("Q13_")]
Hc = r[q13].apply(num).replace(999, np.nan); Hc = Hc.where((Hc >= 1) & (Hc <= 5))
o["hz"] = Hc.mean(axis=1).values

BASEL = {"공사규모": 2, "발주처": 2, "기성공정률": 3, "공사종류": 7}
parts = [pd.get_dummies(o[c], prefix=c, dtype=int).drop(columns=[f"{c}_{b}"], errors="ignore") for c, b in BASEL.items()]
parts.append(pd.get_dummies(o["지역"], prefix="지역", dtype=int).drop(columns=["지역_1"], errors="ignore"))
Cc = pd.concat(parts, axis=1); Cc = Cc.loc[:, ~Cc.columns.duplicated()]
dC = pd.concat([o, Cc], axis=1); dC = dC.loc[:, ~dC.columns.duplicated()]
CTRL = list(Cc.columns) + ["외국인비율", "hz"]

def nbfit(df, yv, cols, target, off, w):
    cols = [c for c in dict.fromkeys(cols) if df[c].astype(float).std() > 0]
    X = sm.add_constant(z(df[cols].astype(float)), has_constant="add")
    m = sm.GLM(df[yv], X, family=sm.families.NegativeBinomial(alpha=1.0),
               offset=off, var_weights=w).fit(scale="X2")
    return m.params[target], m.bse[target], m.pvalues[target], len(df)

# 건설 주모형 + 전년도 통제
b_c, se_c, p_c, n_c = nbfit(dC, "y21", ["인증보유"] + CTRL, "인증보유", np.log(o.종사자수.values), o.WT.values)
dC["y20z"] = np.log1p(o.y20 / o.종사자수)
b_cl, se_cl, p_cl, _ = nbfit(dC, "y21", ["인증보유", "y20z"] + CTRL, "인증보유", np.log(o.종사자수.values), o.WT.values)

# ═════════ 제조·서비스 준비 ═════════
frames = []
for fn, ind in [("제10차 산업안전보건 실태조사_raw data_제조업_230824.csv", "제조"),
                ("제10차 산업안전보건 실태조사_raw data_서비스업_230824.csv", "서비스")]:
    t = rd(DL / fn); t["_ind"] = ind; frames.append(t)

def prep_ms(t):
    m = pd.DataFrame()
    m["y21"] = num(t.Q27_3_1).fillna(0) + num(t.Q27_3_2).fillna(0) + num(t.Q27_3_3).fillna(0)
    allnan = t[["Q27_3_1","Q27_3_2","Q27_3_3"]].apply(num).isna().all(axis=1)
    m["y20"] = num(t.Q27_1_1).fillna(0) + num(t.Q27_1_2).fillna(0) + num(t.Q27_1_3).fillna(0)
    m["N"] = num(t.Q1_1).replace([99999, 999], np.nan)
    m["cert"] = ((num(t.Q13_1) == 1) | (num(t.Q13_2) == 1)).astype(int)
    q14 = [c for c in t.columns if c.startswith("Q14_") and c.count("_") == 1]
    H = t[q14].apply(num).replace(999, np.nan); H = H.where((H >= 1) & (H <= 5))
    m["hz"] = H.mean(axis=1)
    m["WT"] = num(t.WT2); m["SQ3"] = num(t.SQ3); m["SQ5"] = num(t.get("SQ5", 1))
    m["_ind"] = t._ind.values
    ok = (~allnan) & m.N.notna() & (m.N > 0) & (m.y21 <= m.N) & m.WT.notna()
    return m.loc[ok].reset_index(drop=True)

ms = {ind: prep_ms(t) for t, ind in [(frames[0], "제조"), (frames[1], "서비스")]}

def fit_ms(m, lag=False):
    sz = pd.get_dummies(m.SQ3, prefix="sz", dtype=int).iloc[:, 1:]
    rg = pd.get_dummies(m.SQ5, prefix="rg", dtype=int).iloc[:, 1:]
    d_ = pd.concat([m, sz, rg], axis=1)
    cols = ["cert", "hz"] + list(sz.columns) + list(rg.columns)
    if lag:
        d_["y20z"] = np.log1p(d_.y20 / d_.N); cols += ["y20z"]
    return nbfit(d_, "y21", cols, "cert", np.log(d_.N.values), d_.WT.values)

res = {"건설": (b_c, se_c, p_c, n_c)}
res_lag = {"건설": (b_cl, se_cl, p_cl, n_c)}
for ind, m in ms.items():
    res[ind] = fit_ms(m, lag=False)
    res_lag[ind] = fit_ms(m, lag=True)

# ═════════ [A] 내부 메타분석 ═════════
P("=" * 90); P("[A] 3개 산업 내부 메타분석 — 인증 효과"); P("=" * 90)
def meta(tbl, tag):
    P(f"\n  ── {tag} ──")
    P(f"  {'산업':<6} {'IRR':>7} {'95% CI':>18} {'p':>9} {'n':>6} {'가중치':>7}")
    bs = np.array([v[0] for v in tbl.values()]); ses = np.array([v[1] for v in tbl.values()])
    ws = 1 / ses**2
    for (k, v), w in zip(tbl.items(), ws):
        P(f"  {k:<6} {np.exp(v[0]):>7.3f} {f'[{np.exp(v[0]-1.96*v[1]):.3f}, {np.exp(v[0]+1.96*v[1]):.3f}]':>18} {v[2]:>9.4f} {v[3]:>6} {w/ws.sum()*100:>6.1f}%")
    bF = np.sum(ws*bs)/np.sum(ws); seF = np.sqrt(1/np.sum(ws))
    Q = np.sum(ws*(bs-bF)**2); dfq = len(bs)-1
    pQ = stats.chi2.sf(Q, dfq); I2 = max(0, (Q-dfq)/Q)*100 if Q > 0 else 0
    tau2 = max(0, (Q-dfq)/(np.sum(ws)-np.sum(ws**2)/np.sum(ws)))
    wr = 1/(ses**2+tau2); bR = np.sum(wr*bs)/np.sum(wr); seR = np.sqrt(1/np.sum(wr))
    zF = bF/seF; zR = bR/seR
    P(f"\n  고정효과 통합: IRR {np.exp(bF):.3f} [{np.exp(bF-1.96*seF):.3f}, {np.exp(bF+1.96*seF):.3f}]  z={zF:.2f}  p={2*stats.norm.sf(abs(zF)):.4f}")
    P(f"  랜덤효과 통합: IRR {np.exp(bR):.3f} [{np.exp(bR-1.96*seR):.3f}, {np.exp(bR+1.96*seR):.3f}]  z={zR:.2f}  p={2*stats.norm.sf(abs(zR)):.4f}")
    P(f"  이질성: Q={Q:.2f} (df={dfq}, p={pQ:.3f})  I²={I2:.0f}%  → {'산업 간 이질성 없음: 건설 추정치가 이상치 아님' if pQ > .10 else '이질성 존재'}")
    return bF, seF

bF, seF = meta(res, "기본 모형 (규모·지역·위험인식 보정)")
meta(res_lag, "전년도(2020) 재해율 통제 모형")

# ═════════ [B] 베이지안 ═════════
P("\n" + "=" * 90); P("[B] 베이지안 재분석 — '아슬아슬한 p' 재해석"); P("=" * 90)
def bayes(b, se, tag):
    P(f"\n  {tag}  (자료: beta={b:+.4f}, se={se:.4f})")
    for pn, psd in [("약정보 사전분포 N(0, 0.5²)", 0.5), ("★회의적 사전분포 N(0, 0.2²)", 0.2), ("강한 회의 N(0, 0.1²)", 0.1)]:
        prec = 1/psd**2 + 1/se**2
        pb = (b/se**2)/prec; ps = np.sqrt(1/prec)
        pr = stats.norm.cdf(0, pb, ps)
        P(f"    {pn:<28} 사후 IRR {np.exp(pb):.3f} [{np.exp(pb-1.96*ps):.3f}, {np.exp(pb+1.96*ps):.3f}]"
          f"   P(보호효과) = {pr*100:.1f}%")
bayes(b_c, se_c, "건설 주모형")
bayes(b_cl, se_cl, "건설 + 전년도 통제")
bayes(bF, seF, "3개 산업 통합(고정효과)")

# ═════════ [C] 업무상 질병 대조 ═════════
P("\n" + "=" * 90); P("[C] 업무상 질병 대조 (negative-control 성격)"); P("=" * 90)
dis_cols = [c for c in raw.columns if c.startswith("Q27_") and not c.startswith("Q27_3") and not c.startswith("Q27_1")]
P(f"  건설업 질병 관련 후보 컬럼: {dis_cols[:6]}")
if "Q27_4_1" in r.columns:
    o["dis21"] = (num(r.Q27_4_1).fillna(0) + num(r.Q27_4_2).fillna(0) + num(r.Q27_4_3).fillna(0)).values
elif "Q27_2_1" in r.columns:
    o["dis21"] = (num(r.Q27_2_1).fillna(0) + num(r.Q27_2_2).fillna(0) + num(r.Q27_2_3).fillna(0)).values
else:
    o["dis21"] = np.nan
if o.dis21.notna().any() and o.dis21.sum() > 0:
    dC["dis21"] = o.dis21.values
    P(f"  2021 업무상 질병 총 {int(o.dis21.sum())}건 (재해 699건과 비교)")
    b_d, se_d, p_d, _ = nbfit(dC, "dis21", ["인증보유"] + CTRL, "인증보유", np.log(o.종사자수.values), o.WT.values)
    P(f"\n  인증 → 질병:  IRR {np.exp(b_d):.3f} [{np.exp(b_d-1.96*se_d):.3f}, {np.exp(b_d+1.96*se_d):.3f}]  p={p_d:.4f}")
    P(f"  인증 → 사고:  IRR {np.exp(b_c):.3f}  (주모형)")
    P("  해석: 사고에만 효과가 있고 질병에 없으면 '안전관리 경로' 지지 /")
    P("        질병에도 같은 크기로 있으면 보고문화·후광 의심")
else:
    P("  건설업 자료에 질병 문항 없음 또는 전부 0 → 이 검정은 제조·서비스로만")
# 제조·서비스 질병
mfall = pd.concat([frames[0], frames[1]], ignore_index=True)
if "Q27_4_1" in mfall.columns or "Q27_2_1" in mfall.columns:
    key = "Q27_4" if "Q27_4_1" in mfall.columns else "Q27_2"
    mm = prep_ms(mfall)
    src = mfall.loc[mm.index] if len(mm) == len(mfall) else None
    # 재정렬: prep_ms가 인덱스 리셋하므로 다시 구성
    t = mfall
    m2 = pd.DataFrame()
    m2["dis"] = num(t[f"{key}_1"]).fillna(0) + num(t[f"{key}_2"]).fillna(0) + num(t[f"{key}_3"]).fillna(0)
    m2["y21"] = num(t.Q27_3_1).fillna(0) + num(t.Q27_3_2).fillna(0) + num(t.Q27_3_3).fillna(0)
    allnan = t[["Q27_3_1","Q27_3_2","Q27_3_3"]].apply(num).isna().all(axis=1)
    m2["N"] = num(t.Q1_1).replace([99999, 999], np.nan)
    m2["cert"] = ((num(t.Q13_1) == 1) | (num(t.Q13_2) == 1)).astype(int)
    q14 = [c for c in t.columns if c.startswith("Q14_") and c.count("_") == 1]
    H = t[q14].apply(num).replace(999, np.nan); m2["hz"] = H.where((H>=1)&(H<=5)).mean(axis=1)
    m2["WT"] = num(t.WT2); m2["SQ3"] = num(t.SQ3); m2["SQ5"] = num(t.get("SQ5", 1))
    ok = (~allnan) & m2.N.notna() & (m2.N > 0) & m2.WT.notna() & (m2.dis <= m2.N)
    m2 = m2.loc[ok].reset_index(drop=True)
    sz = pd.get_dummies(m2.SQ3, prefix="sz", dtype=int).iloc[:, 1:]
    rg = pd.get_dummies(m2.SQ5, prefix="rg", dtype=int).iloc[:, 1:]
    d2 = pd.concat([m2, sz, rg], axis=1)
    P(f"\n  제조·서비스 질병 총 {int(m2.dis.sum())}건")
    b_dm, se_dm, p_dm, n_dm = nbfit(d2, "dis", ["cert", "hz"] + list(sz.columns) + list(rg.columns),
                                     "cert", np.log(m2.N.values), m2.WT.values)
    P(f"  인증 → 질병(제조·서비스): IRR {np.exp(b_dm):.3f} [{np.exp(b_dm-1.96*se_dm):.3f}, {np.exp(b_dm+1.96*se_dm):.3f}]  p={p_dm:.4f}  n={n_dm}")

# ═════════ [D] 마진 분해 + 신규 상호작용 ═════════
P("\n" + "=" * 90); P("[D] 인증 효과의 마진 분해 — 발생을 막나, 커지는 걸 막나"); P("=" * 90)
Xl = sm.add_constant(z(dC[["인증보유", "log종사자수"] + CTRL].astype(float)), has_constant="add")
ml = sm.GLM((o.y21 > 0).astype(float), Xl, family=sm.families.Binomial(), var_weights=o.WT.values).fit()
b1, s1, p1 = ml.params["인증보유"], ml.bse["인증보유"], ml.pvalues["인증보유"]
P(f"\n  ① 발생 마진 (사고 있냐/없냐, 로짓):     OR  {np.exp(b1):.3f} [{np.exp(b1-1.96*s1):.3f}, {np.exp(b1+1.96*s1):.3f}]  p={p1:.4f}")
pos = dC[o.y21 > 0]
b2, s2, p2, n2 = nbfit(pos, "y21", ["인증보유"] + CTRL, "인증보유",
                        np.log(o.종사자수.values[o.y21 > 0]), o.WT.values[o.y21 > 0])
P(f"  ② 강도 마진 (발생 현장 내 건수, n={n2}): IRR {np.exp(b2):.3f} [{np.exp(b2-1.96*s2):.3f}, {np.exp(b2+1.96*s2):.3f}]  p={p2:.4f}")
P("  (강도는 절단모형 근사 — 해석 주의 문구 필요)")

P("\n  신규 상호작용 (탐색)")
for iv, nm in [("hz", "인증×위험인식"), ("외국인비율", "인증×외국인비율")]:
    dC["_int"] = z(dC[["인증보유"]].astype(float))["인증보유"] * z(dC[[iv]].astype(float))[iv]
    b3, s3, p3, _ = nbfit(dC, "y21", ["인증보유", iv, "_int"] + CTRL, "_int",
                           np.log(o.종사자수.values), o.WT.values)
    P(f"    {nm:<16} IRR {np.exp(b3):.3f}  p={p3:.4f}")

# ═════════ [E] 조절효과 귀무의 베이즈 인수 ═════════
P("\n" + "=" * 90); P("[E] 조절효과 귀무 — BIC 근사 베이즈 인수 (귀무 지지 강도)"); P("=" * 90)
def bf01(cols_base, key_iv, key_mod):
    dd = dC.copy()
    k = f"{key_iv}×{key_mod}"
    dd[k] = z(dd[[key_iv]].astype(float))[key_iv] * z(dd[[key_mod]].astype(float))[key_mod]
    X0 = sm.add_constant(z(dd[cols_base].astype(float)), has_constant="add")
    X1 = sm.add_constant(z(dd[cols_base + [k]].astype(float)), has_constant="add")
    off = np.log(o.종사자수.values)
    m0 = sm.GLM(dd.y21, X0, family=sm.families.NegativeBinomial(alpha=1.0), offset=off).fit()
    m1 = sm.GLM(dd.y21, X1, family=sm.families.NegativeBinomial(alpha=1.0), offset=off).fit()
    return np.exp((m1.bic - m0.bic) / 2)
VA = ["안전조직수준","위원회수준","인증보유"]; VB5 = ["위험성평가수준","교육훈련도움","정리정돈상태","작업중지권","작업반장기여"]
VM = ["전문지도","고용노동부감독","안전보건공단지원"]
base_cols = CTRL + VA + VB5 + VM
for iv, mo in [("작업반장기여", "전문지도"), ("정리정돈상태", "안전보건공단지원"), ("교육훈련도움", "고용노동부감독")]:
    v = bf01(base_cols, iv, mo)
    P(f"  {iv}×{mo:<10}  BF01 = {v:6.1f}  → 귀무가 대립보다 {v:.0f}배 지지")
P("  (Kass-Raftery 기준: 3~20 양호, 20~150 강함)")

P("\n✓ 저장: " + str(REPORT))
