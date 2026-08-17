# -*- coding: utf-8 -*-
"""r07b — AIPW 재설계: 노출량 가중 (person-weighted ATE)

r07의 AIPW는 재해율 R=Y/N 을 사업장 단위로 단순 평균했다.
종사자 10명 현장의 1건(10%)과 500명 현장의 5건(1%)이 동등하게 취급되어
분산이 폭발하고 정책적 의미도 없다.

정책 관련 추정량은 '근로자 1인당' 효과이므로 노출량(N)으로 가중해야 한다.
동시에 결과척도를 (a) 재해율 차이 (b) 재해율 비(rate ratio) 두 가지로 제시한다.
"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression, PoissonRegressor

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"; BASE = HERE.parent.parent
REPORT = OUT / "r07b_report.txt"; log = []
def P(s=""):
    print(s, flush=True); log.append(str(s)); REPORT.write_text("\n".join(log), encoding="utf-8")

VA=["안전조직수준","위원회수준","인증보유"]; VB=["위험성평가수준","교육훈련도움","정리정돈상태","작업중지권","작업반장기여"]
VM=["전문지도","고용노동부감독","안전보건공단지원"]; BASEL={"공사규모":2,"발주처":2,"기성공정률":3,"공사종류":7}
SEED=42

raw = pd.read_csv(BASE/"data"/"raw_2021.csv", encoding="cp949", low_memory=False)
o = pd.read_csv(OUT/"reanalysis_data.csv", encoding="utf-8-sig")
r = raw.loc[~(raw.Q27_3_1.isna()&raw.Q27_3_2.isna()&raw.Q27_3_3.isna())]
r = r.loc[r.Q27_3_3!=30]; r = r.loc[r.Q6!=9]
r = r.loc[~(r.Q10.isin([4,9])|(r.Q10_1==9))]; r = r.loc[r.Q14.notna()]; r = r.loc[r.Q9!=9]
r = r.loc[~(r[["Q4_1","Q4_2","Q4_3","Q4_4"]]==99999).any(axis=1)].reset_index(drop=True)
o = o.copy()
o["사고건수"] = (r.Q27_3_1.fillna(0)+r.Q27_3_2.fillna(0)+r.Q27_3_3.fillna(0)).values
o["WT2"] = pd.to_numeric(r.WT2, errors="coerce").values

parts=[pd.get_dummies(o[c],prefix=c,dtype=int).drop(columns=[f"{c}_{b}"],errors="ignore") for c,b in BASEL.items()]
parts.append(pd.get_dummies(o["지역"],prefix="지역",dtype=int).drop(columns=["지역_1"],errors="ignore"))
ctrl=pd.concat([o[["외국인비율"]]]+parts,axis=1); ctrl=ctrl.loc[:,~ctrl.columns.duplicated()]
d=pd.concat([o,ctrl],axis=1); d=d.loc[:,~d.columns.duplicated()]
COLS=list(ctrl.columns)+VA+VB+VM

Y=o.사고건수.values.astype(float); N=o.종사자수.values.astype(float)
D=o.인증보유.values.astype(int); W=o.WT2.values
Xc=d[[c for c in COLS if c!="인증보유"]].astype(float).values
Xc=(Xc-Xc.mean(0))/np.where(Xc.std(0)==0,1,Xc.std(0))

P("="*84); P("r07b — 노출량 가중 AIPW (이중강건)"); P("="*84)
P(f"\n  n={len(D)}  총 재해자 {int(Y.sum())}명  총 종사자 {int(N.sum())}명")
P(f"  처치 D=인증보유: {D.sum()} ({D.mean()*100:.1f}%)")
P(f"  전체 재해율 = {Y.sum()/N.sum()*100:.4f}%  (근로자 1인당)")
P(f"    보유군   {Y[D==1].sum()/N[D==1].sum()*100:.4f}%   (재해 {int(Y[D==1].sum())} / 종사자 {int(N[D==1].sum())})")
P(f"    미보유군 {Y[D==0].sum()/N[D==0].sum()*100:.4f}%   (재해 {int(Y[D==0].sum())} / 종사자 {int(N[D==0].sum())})")

# ── 교차적합 ──
kf = StratifiedKFold(5, shuffle=True, random_state=SEED)
mu1=np.zeros(len(D)); mu0=np.zeros(len(D)); ps=np.zeros(len(D))
for tr,te in kf.split(Xc,D):
    g=LogisticRegression(max_iter=5000,C=0.5).fit(Xc[tr],D[tr],sample_weight=W[tr])
    ps[te]=g.predict_proba(Xc[te])[:,1]
    for dv,h in ((1,mu1),(0,mu0)):
        m_=tr[D[tr]==dv]
        # 노출량으로 가중한 포아송 → 재해율 적합
        pr=PoissonRegressor(alpha=1e-3,max_iter=5000).fit(Xc[m_], Y[m_]/N[m_], sample_weight=N[m_]*W[m_])
        h[te]=pr.predict(Xc[te])
ps=np.clip(ps,0.05,0.95)

P(f"\n  성향점수 [{ps.min():.3f}, {ps.max():.3f}]  |  절단(0.05/0.95) 적용 사례 "
  f"{int(((ps<=0.05)|(ps>=0.95)).sum())}건")

R = Y/N
psi = (mu1-mu0) + D*(R-mu1)/ps - (1-D)*(R-mu0)/(1-ps)
w = N*W                      # 노출량 × 표본가중치
w = w/w.mean()

def wmean_se(v, w):
    m = np.sum(w*v)/np.sum(w)
    # 가중 평균의 분산 (영향함수)
    var = np.sum(w**2*(v-m)**2)/(np.sum(w)**2)
    return m, np.sqrt(var)

P("\n" + "="*84); P("[A] 재해율 차이 (risk difference, 근로자 1인당)"); P("="*84)
for tag, ww in [("사업장 단위 (비가중)", np.ones(len(psi))),
                ("★노출량 가중", N/N.mean()),
                ("★노출량 × 표본가중치 WT2", w)]:
    m_, se_ = wmean_se(psi, ww)
    zz = m_/se_
    P(f"\n  {tag}")
    P(f"    ATE = {m_*100:+.5f} %p   SE {se_*100:.5f}   95% CI [{(m_-1.96*se_)*100:+.5f}, {(m_+1.96*se_)*100:+.5f}]")
    P(f"    z = {zz:.3f}   p = {2*(1-stats.norm.cdf(abs(zz))):.4f}"
      f"   {'★유의' if abs(zz)>1.96 else ''}")

# ── 재해율 비 (rate ratio) ──
P("\n" + "="*84); P("[B] 재해율 비 (rate ratio) — 노출량 가중"); P("="*84)
m1,_ = wmean_se(mu1 + D*(R-mu1)/ps, w)
m0,_ = wmean_se(mu0 + (1-D)*(R-mu0)/(1-ps), w)
P(f"\n  E[재해율 | 전원 인증보유]  = {m1*100:.4f}%")
P(f"  E[재해율 | 전원 미보유]    = {m0*100:.4f}%")
P(f"  ★Rate Ratio = {m1/m0:.4f}   → 인증 시 재해율 {(1-m1/m0)*100:+.1f}%")

# 부트스트랩 CI
rng=np.random.default_rng(SEED); rr=[]
idx=np.arange(len(D))
for _ in range(2000):
    s=rng.choice(idx,len(idx),replace=True)
    a,_=wmean_se((mu1+D*(R-mu1)/ps)[s], w[s]); b,_=wmean_se((mu0+(1-D)*(R-mu0)/(1-ps))[s], w[s])
    if b>0: rr.append(a/b)
rr=np.array(rr); lo,hi=np.percentile(rr,[2.5,97.5])
P(f"  부트스트랩 2000회 95% CI = [{lo:.4f}, {hi:.4f}]   {'★1 미포함' if hi<1 or lo>1 else '1 포함'}")

P("\n" + "="*84); P("[C] 회귀 결과와 대조"); P("="*84)
P("  음이항 회귀(가중)      IRR = 0.846   95% CI [0.726, 0.986]   p=0.032")
P(f"  AIPW 이중강건          RR  = {m1/m0:.3f}   95% CI [{lo:.3f}, {hi:.3f}]")
P("  → 두 추정치가 같은 방향·비슷한 크기이면 교란 보정에 강건한 것으로 해석")

P("\n\n✓ 저장: " + str(REPORT))
