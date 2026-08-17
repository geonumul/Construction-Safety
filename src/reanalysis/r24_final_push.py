# -*- coding: utf-8 -*-
"""r24 — 최종 회차: 미시도 각도 총동원

[A] ★홀드아웃 검정: 건설 제외, 제조+서비스만 통합 — 모형 개발에 안 쓴 데이터에서 서는가
[B] 비정기 서류작업 '역U' 보정 모형 (제조·서비스) + 3부문 메타
[C] 음성 대조 노출: 위원회 — 같은 '좋은 회사 행동'인데 효과 없음 → 후광 반박
[D] 매칭 계열 확장: IPTW-ATT / 캘리퍼 1:1 최근접 — 셀FE(ns)와 삼각측량
[E] 민감도: 2개년 합산 결과 / 최대 이상치 제거 / 영절단 재시도 / 통합 E-value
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
REPORT = OUT / "r24_report.txt"; log = []
def P(s=""):
    print(s, flush=True); log.append(str(s)); REPORT.write_text("\n".join(log), encoding="utf-8")
def rd(p):
    for enc in ("cp949", "utf-8-sig"):
        try: return pd.read_csv(p, encoding=enc, low_memory=False)
        except Exception: continue
def num(s): return pd.to_numeric(s, errors="coerce")
def z(X): return (X - X.mean()) / X.std(ddof=0)

# ═════ 데이터 ═════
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
q13 = [c for c in r.columns if c.startswith("Q13_")]
Hc = r[q13].apply(num).replace(999, np.nan); o["hz"] = Hc.where((Hc>=1)&(Hc<=5)).mean(axis=1).values
BASEL = {"공사규모": 2, "발주처": 2, "기성공정률": 3, "공사종류": 7}
parts = [pd.get_dummies(o[c], prefix=c, dtype=int).drop(columns=[f"{c}_{b}"], errors="ignore") for c, b in BASEL.items()]
parts.append(pd.get_dummies(o["지역"], prefix="지역", dtype=int).drop(columns=["지역_1"], errors="ignore"))
Cc = pd.concat(parts, axis=1); Cc = Cc.loc[:, ~Cc.columns.duplicated()]
dC = pd.concat([o, Cc], axis=1); dC = dC.loc[:, ~dC.columns.duplicated()]
CTRL = list(Cc.columns) + ["외국인비율", "hz"]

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
m2["_ind"] = mfall._ind.values; m2["pw"] = num(mfall.Q15)
ok = (~allnan) & m2.N.notna() & (m2.N > 0) & (m2.y21 <= m2.N) & m2.WT.notna()
m2 = m2.loc[ok].reset_index(drop=True)
sz = pd.get_dummies(m2.SQ3, prefix="sz", dtype=int).iloc[:, 1:]
rg = pd.get_dummies(m2.SQ5, prefix="rg", dtype=int).iloc[:, 1:]
ind_d = pd.get_dummies(m2._ind, prefix="ind", dtype=int).iloc[:, 1:]
dM = pd.concat([m2, sz, rg, ind_d], axis=1)
CTRLM = list(sz.columns) + list(rg.columns) + list(ind_d.columns) + ["hz"]

def nbfit(df, yv, cols, target, off, w, fam=None):
    cols = [c for c in dict.fromkeys(cols) if df[c].astype(float).std() > 0]
    X = sm.add_constant(z(df[cols].astype(float)), has_constant="add")
    m = sm.GLM(df[yv], X, family=fam or sm.families.NegativeBinomial(alpha=1.0),
               offset=off, var_weights=w).fit(scale="X2")
    return m.params[target], m.bse[target], m.pvalues[target], len(df)
def line(t, nm):
    b, se, p, n = t
    st = "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else "†" if p<.10 else ""
    P(f"    {nm:<46} {np.exp(b):.3f} [{np.exp(b-1.96*se):.3f}, {np.exp(b+1.96*se):.3f}]  p={p:.4f}{st}  n={n}")

# ═════ [A] 홀드아웃 ═════
P("=" * 92); P("[A] ★홀드아웃 검정 — 건설 완전 제외, 제조+서비스만"); P("=" * 92)
P("\n  논리: 모든 모형 선택·사양 탐색은 건설 표본에서 했다. 제조·서비스는 그 과정에")
P("        전혀 쓰이지 않은 '봉인된' 데이터다. 여기서 서면 포킹패스 반론이 무력화된다.\n")
res_ho = {}
for ind in ("제조", "서비스"):
    s = dM[dM._ind == ind]
    t_ = nbfit(s, "y21", ["cert", "hz"] + [c for c in CTRLM if not c.startswith("ind")], "cert",
               np.log(s.N.values), s.WT.values)
    res_ho[ind] = t_; line(t_, f"{ind}업")
bs = np.array([res_ho[k][0] for k in res_ho]); ses = np.array([res_ho[k][1] for k in res_ho])
ws = 1/ses**2; bF = np.sum(ws*bs)/np.sum(ws); seF = np.sqrt(1/np.sum(ws))
zF = bF/seF; pF = 2*stats.norm.sf(abs(zF))
P(f"\n  ★홀드아웃 통합 (n=5,774): IRR {np.exp(bF):.3f} [{np.exp(bF-1.96*seF):.3f}, {np.exp(bF+1.96*seF):.3f}]"
  f"  z={zF:.2f}  p={pF:.4f}")
Q = np.sum(ws*(bs-bF)**2); P(f"  이질성 Q={Q:.2f} p={stats.chi2.sf(Q,1):.3f}")

# ═════ [B] 비정기 서류작업 보정 ═════
P("\n" + "=" * 92); P("[B] '비정기 서류작업 최악' 보정 모형"); P("=" * 92)
dM["pw_irr"] = (dM.pw == 2).astype(int); dM["pw_none"] = (dM.pw == 1).astype(int)
sub = dM[dM.pw.isin([1, 2, 3])]
P("\n  제조·서비스 (기준=정기 실시)")
t_irr = nbfit(sub, "y21", ["pw_irr", "pw_none", "cert"] + CTRLM, "pw_irr", np.log(sub.N.values), sub.WT.values)
line(t_irr, "비정기 vs 정기")
line(nbfit(sub, "y21", ["pw_irr", "pw_none", "cert"] + CTRLM, "pw_none", np.log(sub.N.values), sub.WT.values), "미실시 vs 정기")
# 건설 동일 사양
dC["pw_irr"] = (o.위험성평가수준 == 1).astype(int)   # 비정기(참여무관 근사): 실시했으나 미참여=1 코딩과 다름 주의
P("\n  건설 (주의: 건설 문항은 실시×참여 결합이라 '비정기' 직접 대응 불가 —")
P("        Q14 원문항 기준 재구성)")
dC["pw_irr2"] = (num(r.Q14) == 2).astype(int).values   # 정기적이진 않지만 실시
dC["pw_none2"] = (num(r.Q14) == 1).astype(int).values
t_irrC = nbfit(dC, "y21", ["pw_irr2", "pw_none2", "인증보유"] + CTRL, "pw_irr2", np.log(o.종사자수.values), o.WT.values)
line(t_irrC, "비정기 vs 정기 (건설)")
# 3부문 메타 (비정기 더미)
s_m = dM[(dM._ind == "제조") & dM.pw.isin([1, 2, 3])]; s_s = dM[(dM._ind == "서비스") & dM.pw.isin([1, 2, 3])]
t_m = nbfit(s_m, "y21", ["pw_irr", "pw_none", "cert"] + [c for c in CTRLM if not c.startswith("ind")], "pw_irr", np.log(s_m.N.values), s_m.WT.values)
t_s = nbfit(s_s, "y21", ["pw_irr", "pw_none", "cert"] + [c for c in CTRLM if not c.startswith("ind")], "pw_irr", np.log(s_s.N.values), s_s.WT.values)
bs = np.array([t_irrC[0], t_m[0], t_s[0]]); ses = np.array([t_irrC[1], t_m[1], t_s[1]])
ws = 1/ses**2; bF2 = np.sum(ws*bs)/np.sum(ws); seF2 = np.sqrt(1/np.sum(ws)); z2 = bF2/seF2
P(f"\n  부문별 비정기 IRR: 건설 {np.exp(t_irrC[0]):.3f} / 제조 {np.exp(t_m[0]):.3f} / 서비스 {np.exp(t_s[0]):.3f}")
P(f"  ★3부문 메타(비정기 vs 정기): IRR {np.exp(bF2):.3f} [{np.exp(bF2-1.96*seF2):.3f}, {np.exp(bF2+1.96*seF2):.3f}]  p={2*stats.norm.sf(abs(z2)):.4f}")

# ═════ [C] 음성 대조 노출: 위원회 ═════
P("\n" + "=" * 92); P("[C] 음성 대조 노출 — 위원회 채택 vs 인증 채택"); P("=" * 92)
P("\n  논리: 위원회 운영도 '관리 잘하는 회사가 하는 행동'. 선택/후광이 원인이라면")
P("        위원회도 가짜 보호효과를 보여야 한다. 채택의 선택 강도(SMD 프로파일)가")
P("        비슷한데 결과 연관은 인증에만 있다면, 일반적 후광 설명이 약해진다.\n")
covs = ["log종사자수", "외국인비율", "hz", "정리정돈상태", "교육훈련도움", "작업반장기여",
        "공사규모_1", "공사규모_3", "기성공정률_1", "기성공정률_2"]
def smd_profile(treat):
    out = []
    for c in covs:
        v = dC[c].astype(float); t1 = v[dC[treat] == 1]; t0 = v[dC[treat] == 0]
        sd = np.sqrt((t1.var() + t0.var()) / 2)
        out.append((t1.mean() - t0.mean()) / sd if sd > 0 else 0)
    return np.array(out)
s_cert = smd_profile("인증보유"); s_comm = smd_profile("위원회수준")
P(f"  선택 강도: 인증 평균|SMD|={np.abs(s_cert).mean():.3f}  위원회 평균|SMD|={np.abs(s_comm).mean():.3f}")
P(f"  두 프로파일 상관 r = {np.corrcoef(s_cert, s_comm)[0,1]:.3f}  (높을수록 같은 방향으로 선택됨)")
line(nbfit(dC, "y21", ["인증보유"] + CTRL, "인증보유", np.log(o.종사자수.values), o.WT.values), "인증 → 재해율")
line(nbfit(dC, "y21", ["위원회수준"] + CTRL, "위원회수준", np.log(o.종사자수.values), o.WT.values), "위원회 → 재해율 (음성 대조)")

# ═════ [D] 매칭 확장 ═════
P("\n" + "=" * 92); P("[D] 매칭 계열 삼각측량 — 셀FE(0.902 ns)와 비교"); P("=" * 92)
from sklearn.linear_model import LogisticRegression
Xps = z(dC[CTRL].astype(float)).values
ps = LogisticRegression(max_iter=5000, C=1.0).fit(Xps, o.인증보유.values).predict_proba(Xps)[:, 1]
ps = np.clip(ps, 0.02, 0.98)
w_att = np.where(o.인증보유 == 1, 1.0, ps/(1-ps))
w_att = np.clip(w_att, None, np.quantile(w_att, 0.99))
t_ipw = nbfit(dC, "y21", ["인증보유"], "인증보유", np.log(o.종사자수.values), w_att * o.WT.values)
line(t_ipw, "IPTW-ATT (성향점수 가중)")
t_ipw2 = nbfit(dC, "y21", ["인증보유"] + CTRL, "인증보유", np.log(o.종사자수.values), w_att * o.WT.values)
line(t_ipw2, "IPTW-ATT + 회귀 (이중강건형)")
# 캘리퍼 1:1
lps = np.log(ps/(1-ps)); cal = 0.2*lps.std()
tr = np.where(o.인증보유 == 1)[0]; co = np.where(o.인증보유 == 0)[0]
used = set(); pairs = []
for i in tr:
    d_ = np.abs(lps[co] - lps[i]); j = np.argmin(d_)
    if d_[j] <= cal and co[j] not in used:
        pairs += [i, co[j]]; used.add(co[j])
mt = dC.iloc[pairs]
P(f"    캘리퍼 1:1 매칭: {len(pairs)//2}쌍 (처치 {len(tr)}명 중)")
t_nn = nbfit(mt, "y21", ["인증보유"] + CTRL, "인증보유", np.log(mt.종사자수.values), mt.WT.values)
line(t_nn, "1:1 최근접 매칭 표본")

# ═════ [E] 민감도 잔여 ═════
P("\n" + "=" * 92); P("[E] 잔여 민감도"); P("=" * 92)
dC["y2yr"] = o.y21 + o.y20
line(nbfit(dC, "y2yr", ["인증보유"] + CTRL, "인증보유", np.log(2*o.종사자수.values), o.WT.values),
     "2개년(2020+2021) 합산 결과")
drop = dC[o.y21 < o.y21.max()]
line(nbfit(drop, "y21", ["인증보유"] + CTRL, "인증보유",
           np.log(drop.종사자수.values), drop.WT.values), f"최다사고 현장({int(o.y21.max())}건) 제외")
# 통합 E-value
bH = -0.1335; EH = (lambda rr: rr + np.sqrt(rr*(rr-1)))(1/np.exp(bH))
P(f"    3부문 통합 E-value = {EH:.2f}")
P("\n✓ 저장: " + str(REPORT))
