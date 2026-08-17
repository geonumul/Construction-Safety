# -*- coding: utf-8 -*-
"""r07 — 통계 뼈대 완성
(1) 표본가중치 WT2 반영
(2) 영과잉 음이항(ZINB) 비교 — 0건 71.6%
(3) 심각도 분리 (경상 / 중대: 90일이상+사망)
(4) 교차적합 AIPW(이중강건) — 인증보유 효과의 준인과 추정
(5) 성향점수 중첩(overlap) 진단
"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, PoissonRegressor

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"; BASE = HERE.parent.parent
REPORT = OUT / "r07_report.txt"
log = []
def P(s=""):
    print(s, flush=True); log.append(str(s)); REPORT.write_text("\n".join(log), encoding="utf-8")

VA = ["안전조직수준", "위원회수준", "인증보유"]
VB = ["위험성평가수준", "교육훈련도움", "정리정돈상태", "작업중지권", "작업반장기여"]
VM = ["전문지도", "고용노동부감독", "안전보건공단지원"]
BASEL = {"공사규모": 2, "발주처": 2, "기성공정률": 3, "공사종류": 7}
SEED = 42

# ── 자료 (건수·가중치 포함) ──
raw = pd.read_csv(BASE / "data" / "raw_2021.csv", encoding="cp949", low_memory=False)
o = pd.read_csv(OUT / "reanalysis_data.csv", encoding="utf-8-sig")
r = raw.loc[~(raw.Q27_3_1.isna() & raw.Q27_3_2.isna() & raw.Q27_3_3.isna())]
r = r.loc[r.Q27_3_3 != 30]; r = r.loc[r.Q6 != 9]
r = r.loc[~(r.Q10.isin([4, 9]) | (r.Q10_1 == 9))]
r = r.loc[r.Q14.notna()]; r = r.loc[r.Q9 != 9]
r = r.loc[~(r[["Q4_1", "Q4_2", "Q4_3", "Q4_4"]] == 99999).any(axis=1)].reset_index(drop=True)
assert len(r) == len(o) == 1372

o = o.copy()
o["사고건수"] = (r.Q27_3_1.fillna(0) + r.Q27_3_2.fillna(0) + r.Q27_3_3.fillna(0)).values
o["경상건수"] = r.Q27_3_1.fillna(0).values
o["중대건수"] = (r.Q27_3_2.fillna(0) + r.Q27_3_3.fillna(0)).values
o["WT2"] = pd.to_numeric(r.WT2, errors="coerce").values

P("=" * 84); P("r07 — 가중치·영과잉·심각도·이중강건 추정"); P("=" * 84)
P(f"\n  n={len(o)}  총 재해자 {int(o.사고건수.sum())}명 (경상 {int(o.경상건수.sum())} / 중대 {int(o.중대건수.sum())})")
P(f"  WT2 가중치: min {o.WT2.min():.3f}  median {o.WT2.median():.3f}  max {o.WT2.max():.3f}  합 {o.WT2.sum():.1f}")
P(f"  0건 사업장 {int((o.사고건수==0).sum())} ({(o.사고건수==0).mean()*100:.1f}%)")

parts = [pd.get_dummies(o[c], prefix=c, dtype=int).drop(columns=[f"{c}_{b}"], errors="ignore")
         for c, b in BASEL.items()]
parts.append(pd.get_dummies(o["지역"], prefix="지역", dtype=int).drop(columns=["지역_1"], errors="ignore"))
ctrl = pd.concat([o[["외국인비율"]]] + parts, axis=1); ctrl = ctrl.loc[:, ~ctrl.columns.duplicated()]
d = pd.concat([o, ctrl], axis=1); d = d.loc[:, ~d.columns.duplicated()]
def z(X): return (X - X.mean()) / X.std(ddof=0)
COLS = list(ctrl.columns) + VA + VB + VM
X = sm.add_constant(z(d[COLS].astype(float)), has_constant="add")
OFF = np.log(o.종사자수.values)
FOCUS = ["인증보유", "정리정돈상태", "위원회수준", "안전조직수준"]

def show(m, tag):
    P(f"\n  ── {tag} ──")
    P(f"     {'변수':<16} {'beta':>9} {'SE':>8} {'p':>9} {'IRR':>7} {'95% CI(IRR)':>20}")
    for v in FOCUS:
        if v not in m.params.index: continue
        b, se, p = m.params[v], m.bse[v], m.pvalues[v]
        st = "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else "†" if p<.10 else ""
        lo, hi = np.exp(b - 1.96*se), np.exp(b + 1.96*se)
        P(f"     {v:<16} {b:>+9.4f} {se:>8.4f} {p:>9.4f}{st:<3} {np.exp(b):>6.3f} {f'[{lo:.3f}, {hi:.3f}]':>20}")

# ── (1) 가중 vs 비가중 ──
P("\n" + "=" * 84); P("[1] 표본가중치 WT2 반영 (국가승인통계 필수)"); P("=" * 84)
m_unw = sm.GLM(o.사고건수, X, family=sm.families.NegativeBinomial(alpha=1.0), offset=OFF).fit(scale="X2")
m_wt = sm.GLM(o.사고건수, X, family=sm.families.NegativeBinomial(alpha=1.0), offset=OFF,
              var_weights=o.WT2.values).fit(scale="X2")
show(m_unw, "비가중 (기존)")
show(m_wt, "★가중 WT2 (정식)")
P(f"\n     인증보유 계수 변화: {m_unw.params['인증보유']:+.4f} → {m_wt.params['인증보유']:+.4f} "
  f"({(m_wt.params['인증보유']-m_unw.params['인증보유']):+.4f})")

# ── (2) 영과잉 음이항 ──
P("\n" + "=" * 84); P("[2] 영과잉(ZINB) vs 일반 음이항 — 0건이 71.6%"); P("=" * 84)
try:
    zinb = sm.ZeroInflatedNegativeBinomialP(o.사고건수, X, exog_infl=sm.add_constant(np.ones(len(o))),
                                            offset=OFF, p=2).fit(disp=0, maxiter=800)
    nb_plain = sm.NegativeBinomial(o.사고건수, X, loglike_method="nb2", offset=OFF).fit(disp=0, maxiter=800)
    P(f"  ZINB  AIC={zinb.aic:.1f}   NB2  AIC={nb_plain.aic:.1f}")
    lr = 2 * (zinb.llf - nb_plain.llf)
    P(f"  Vuong 대용 우도비: {lr:.3f}  → {'ZINB 우세' if lr > 3.84 else '★영과잉 보정 불필요 (일반 NB로 충분)'}")
    show(zinb, "ZINB")
except Exception as e:
    P(f"  ZINB 적합 실패: {e}")

# ── (3) 심각도 분리 ──
P("\n" + "=" * 84); P("[3] 심각도 분리 모형"); P("=" * 84)
for nm, col in [("경상 (요양 4~89일)", "경상건수"), ("중대 (90일이상+사망)", "중대건수")]:
    yv = o[col]
    if yv.sum() < 20:
        P(f"\n  [{nm}] 총 {int(yv.sum())}건 — 표본 부족, 참고용")
    mm = sm.GLM(yv, X, family=sm.families.NegativeBinomial(alpha=1.0), offset=OFF,
                var_weights=o.WT2.values).fit(scale="X2")
    show(mm, f"{nm}  (총 {int(yv.sum())}건)")

# ── (4) 교차적합 AIPW ──
P("\n" + "=" * 84); P("[4] 교차적합 AIPW (이중강건) — 인증보유 → 재해율"); P("=" * 84)
Xc = d[[c for c in COLS if c != "인증보유"]].astype(float).values
D = o.인증보유.values.astype(int)
Y = o.사고건수.values.astype(float)
N = o.종사자수.values.astype(float)
R = Y / N                                    # 재해율
P(f"\n  처치 D=인증보유: 보유 {D.sum()} ({D.mean()*100:.1f}%) / 미보유 {(1-D).sum()}")
P(f"  결과 R=재해자수/종사자수: 평균 {R.mean()*100:.4f}%")

kf = StratifiedKFold(5, shuffle=True, random_state=SEED)
mu1 = np.zeros(len(D)); mu0 = np.zeros(len(D)); ps = np.zeros(len(D))
for tr, te in kf.split(Xc, D):
    g = LogisticRegression(max_iter=3000, C=1.0).fit(Xc[tr], D[tr])
    ps[te] = g.predict_proba(Xc[te])[:, 1]
    for dval, holder in ((1, mu1), (0, mu0)):
        m_ = tr[D[tr] == dval]
        pr = PoissonRegressor(alpha=1e-4, max_iter=3000).fit(Xc[m_], Y[m_] / N[m_])
        holder[te] = pr.predict(Xc[te])
ps = np.clip(ps, 0.02, 0.98)
psi = (mu1 - mu0) + D * (R - mu1) / ps - (1 - D) * (R - mu0) / (1 - ps)
ate = psi.mean(); se = psi.std(ddof=1) / np.sqrt(len(psi))
P(f"\n  성향점수 범위 [{ps.min():.3f}, {ps.max():.3f}]   (중첩 양호 = 0.05~0.95 내)")
P(f"  극단 성향점수(<0.05 또는 >0.95) 사례: {int(((ps<0.05)|(ps>0.95)).sum())}건")
P(f"\n  ★ATE (인증보유의 재해율 효과)")
P(f"     = {ate*100:+.5f} %p    SE {se*100:.5f}    95% CI [{(ate-1.96*se)*100:+.5f}, {(ate+1.96*se)*100:+.5f}] %p")
P(f"     z = {ate/se:.3f},  p = {2*(1-stats.norm.cdf(abs(ate/se))):.4f}")
P(f"     미보유군 평균 재해율 {R[D==0].mean()*100:.4f}% 대비 상대 변화 {ate/R[D==0].mean()*100:+.1f}%")

# 단순 비교 (교란 미보정)
P(f"\n  참고 — 보정 없는 단순 비교: 보유 {R[D==1].mean()*100:.4f}% vs 미보유 {R[D==0].mean()*100:.4f}%"
  f"  (차이 {(R[D==1].mean()-R[D==0].mean())*100:+.4f}%p)")

P("\n\n✓ 저장: " + str(REPORT))
