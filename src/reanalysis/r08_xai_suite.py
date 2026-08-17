# -*- coding: utf-8 -*-
"""r08 — XAI 본편

기존 XAI의 문제
  · 이진 분류 RF에 SHAP → RF가 LR을 못 이겨 XAI 사용 명분이 약함
  · SHAP dependence 는 '주변부' 관계라 다른 변수를 고정하지 않음 → 임계 패턴이 교란일 수 있음
  · SHAP 상호작용값에 귀무분포가 없어 유의성 주장 불가

개선
  (1) 포아송 목적함수 GBM + 노출량 offset → 재해율을 직접 학습한 모형에 SHAP
  (2) SHAP 상호작용 순열검정을 24쌍 전체로 확장 + FDR 보정
      (한 번의 순열이 전체 상호작용 행렬을 주므로 1쌍과 동일 비용)
  (3) ALE(누적국소효과) — 조건부 효과라 상관된 변수에 강건. 임계 주장 재검증
  (4) SHAP 중요도 부트스트랩 신뢰구간 — 순위 안정성
"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import lightgbm as lgb, shap
from scipy import stats

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"; BASE = HERE.parent.parent
REPORT = OUT / "r08_report.txt"; log = []
def P(s=""):
    print(s, flush=True); log.append(str(s)); REPORT.write_text("\n".join(log), encoding="utf-8")

VA=["안전조직수준","위원회수준","인증보유"]; VB=["위험성평가수준","교육훈련도움","정리정돈상태","작업중지권","작업반장기여"]
VM=["전문지도","고용노동부감독","안전보건공단지원"]; BASEL={"공사규모":2,"발주처":2,"기성공정률":3,"공사종류":7}
SEED=42

raw=pd.read_csv(BASE/"data"/"raw_2021.csv",encoding="cp949",low_memory=False)
o=pd.read_csv(OUT/"reanalysis_data.csv",encoding="utf-8-sig")
r=raw.loc[~(raw.Q27_3_1.isna()&raw.Q27_3_2.isna()&raw.Q27_3_3.isna())]
r=r.loc[r.Q27_3_3!=30]; r=r.loc[r.Q6!=9]; r=r.loc[~(r.Q10.isin([4,9])|(r.Q10_1==9))]
r=r.loc[r.Q14.notna()]; r=r.loc[r.Q9!=9]
r=r.loc[~(r[["Q4_1","Q4_2","Q4_3","Q4_4"]]==99999).any(axis=1)].reset_index(drop=True)
o=o.copy(); o["사고건수"]=(r.Q27_3_1.fillna(0)+r.Q27_3_2.fillna(0)+r.Q27_3_3.fillna(0)).values
o["WT2"]=pd.to_numeric(r.WT2,errors="coerce").values

parts=[pd.get_dummies(o[c],prefix=c,dtype=int).drop(columns=[f"{c}_{b}"],errors="ignore") for c,b in BASEL.items()]
parts.append(pd.get_dummies(o["지역"],prefix="지역",dtype=int).drop(columns=["지역_1"],errors="ignore"))
X=pd.concat([o[["외국인비율"]+VA+VB+VM]]+parts,axis=1); X=X.loc[:,~X.columns.duplicated()]
y=o.사고건수.values.astype(float); N=o.종사자수.values.astype(float); W=o.WT2.values
BASE_RATE=y.sum()/N.sum()            # 전체 재해율 (근로자 1인당)
INIT=np.log(N*BASE_RATE)             # 노출량 offset — 기준 재해율로 보정해 절편을 미리 맞춤
FOCUS=VA+VB+VM

P("="*86); P("r08 — XAI 본편: 재해율 학습 모형 기반 해석"); P("="*86)
P(f"\n  n={len(y)}  총 재해자 {int(y.sum())}  변수 {X.shape[1]}개")
P(f"  기준 재해율 {BASE_RATE*100:.4f}% (근로자 1인당)")
P(f"  목적함수 poisson · init_score = log(종사자수 × 기준재해율) → 모형이 '재해율 배수'를 학습")

PARAMS=dict(objective="poisson", n_estimators=400, learning_rate=0.05, num_leaves=15,
            min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=1.0, min_split_gain=0.0, random_state=SEED, verbose=-1)

def fit(yy, Xd=None, init=None, w=None):
    m=lgb.LGBMRegressor(**PARAMS)
    m.fit(X if Xd is None else Xd, yy,
          init_score=INIT if init is None else init,
          sample_weight=W if w is None else w)
    return m

def predict_count(m, Xd, init):
    """raw_score + init_score 를 직접 합산해 지수화 (predict()는 init_score를 포함하지 않음)"""
    return np.exp(m.predict(Xd, raw_score=True) + init)

model=fit(y)
pred=predict_count(model, X, INIT)
P(f"  적합 확인: 예측 총 재해자 {pred.sum():.1f} vs 실제 {y.sum():.0f}   "
  f"(비 {pred.sum()/y.sum():.3f})")
if not (0.7 < pred.sum()/y.sum() < 1.4):
    P("  ⚠ 적합 이상 — 이후 결과 신뢰 불가")

# ── (1) SHAP 전역 중요도 + 부트스트랩 CI ──
P("\n"+"="*86); P("[1] SHAP 전역 중요도 (재해율 척도) + 부트스트랩 95% CI"); P("="*86)
expl=shap.TreeExplainer(model)
sv=expl.shap_values(X)
imp=np.abs(sv).mean(0)
order=np.argsort(-imp)

NB=200; rng=np.random.default_rng(SEED); boot=np.zeros((NB,X.shape[1]))
idx=np.arange(len(y))
for b in range(NB):
    s=rng.choice(idx,len(idx),replace=True)
    mb=fit(y[s], X.iloc[s], INIT[s], W[s])
    boot[b]=np.abs(shap.TreeExplainer(mb).shap_values(X.iloc[s])).mean(0)
lo=np.percentile(boot,2.5,axis=0); hi=np.percentile(boot,97.5,axis=0)

P(f"\n  {'순위':>3} {'변수':<18} {'mean|SHAP|':>11} {'95% CI':>22} {'구분':>10}")
def kind(c):
    if c in VA: return "독립A"
    if c in VB: return "독립B"
    if c in VM: return "조절"
    return "통제"
for i, j in enumerate(order[:15], 1):
    c=X.columns[j]
    P(f"  {i:>3} {c:<18} {imp[j]:>11.5f} {f'[{lo[j]:.5f}, {hi[j]:.5f}]':>22} {kind(c):>10}")

P(f"\n  안전관리 변수(독립·조절)만 추린 순위")
sub=[j for j in order if X.columns[j] in FOCUS]
for i,j in enumerate(sub,1):
    c=X.columns[j]
    P(f"  {i:>3} {c:<18} {imp[j]:>11.5f} {f'[{lo[j]:.5f}, {hi[j]:.5f}]':>22} {kind(c):>10}")

# ── (2) SHAP 상호작용 순열검정: 24쌍 전체 ──
P("\n"+"="*86); P("[2] SHAP 상호작용 순열검정 — 독립 8 × 조절 3 = 24쌍 전체"); P("="*86)
IVS=VA+VB; PAIRS=[(a,b) for a in IVS for b in VM]
ii=[(X.columns.get_loc(a), X.columns.get_loc(b)) for a,b in PAIRS]
SUB=300; NPERM=150
sidx=rng.choice(len(X),SUB,replace=False)

def inter_vec(mm):
    iv=shap.TreeExplainer(mm).shap_interaction_values(X.iloc[sidx])
    return np.array([np.abs(iv[:,a,b]).mean() for a,b in ii])

obs=inter_vec(model)
P(f"\n  설정: LightGBM poisson, SHAP 표본 {SUB}행, 라벨 순열 {NPERM}회")
P(f"  (한 번의 순열이 24쌍 전체의 귀무분포를 동시에 제공)")
null=np.zeros((NPERM,len(PAIRS)))
for b in range(NPERM):
    yp=rng.permutation(y)
    null[b]=inter_vec(fit(yp))
    if (b+1)%30==0: P(f"    {b+1}/{NPERM}회 완료")

pv=np.array([(np.sum(null[:,k]>=obs[k])+1)/(NPERM+1) for k in range(len(PAIRS))])
res=pd.DataFrame({"상호작용":[f"{a}×{b}" for a,b in PAIRS],
                  "관측":obs, "귀무평균":null.mean(0), "순열p":pv}).sort_values("순열p").reset_index(drop=True)
k=len(res); res["BH임계"]=(res.index+1)/k*0.05; res["BH유의"]=res["순열p"]<=res["BH임계"]
P(f"\n  {'상호작용':<28} {'관측':>10} {'귀무평균':>10} {'순열p':>8} {'BH':>4}")
for _,x in res.head(12).iterrows():
    st="**" if x["순열p"]<.01 else "*" if x["순열p"]<.05 else "†" if x["순열p"]<.10 else ""
    P(f"  {x['상호작용']:<28} {x['관측']:>10.6f} {x['귀무평균']:>10.6f} {x['순열p']:>8.4f}{st:<3} {'✓' if x['BH유의'] else '✗':>2}")
P(f"\n  순열 p<0.05: {int((res['순열p']<0.05).sum())}쌍 | BH(FDR 0.05) 통과: {int(res['BH유의'].sum())}쌍")
res.to_csv(OUT/"t4_shap_interaction_perm_all24.csv",index=False,encoding="utf-8-sig")

# ── (3) ALE ──
P("\n"+"="*86); P("[3] ALE(누적국소효과) — 조건부 효과, 상관 변수에 강건"); P("="*86)
def ale(model, X, col, bins=None):
    """누적국소효과 — 로그 재해율 척도. raw_score 사용(offset 무관하게 상대효과)"""
    x=X[col].values
    if bins is None:
        q=np.unique(np.quantile(x,np.linspace(0,1,11)))
        bins=q if len(q)>2 else np.unique(x)
    if len(bins)<2: return None,None
    eff=[]
    for i in range(len(bins)-1):
        m=(x>=bins[i])&(x<=bins[i+1]) if i==len(bins)-2 else (x>=bins[i])&(x<bins[i+1])
        if m.sum()==0: eff.append(0.0); continue
        Xl=X[m].copy(); Xu=X[m].copy()
        Xl[col]=bins[i]; Xu[col]=bins[i+1]
        dl=model.predict(Xl, raw_score=True); du=model.predict(Xu, raw_score=True)
        eff.append(np.mean(du-dl))
    cum=np.concatenate([[0],np.cumsum(eff)])
    cum=cum-np.mean(cum)
    return bins, cum

for col in ["정리정돈상태","인증보유","위험성평가수준"]:
    b_,c_=ale(model,X,col)
    if b_ is None: continue
    P(f"\n  [{col}]  (값 → 재해율 로그스케일 효과, 평균 0 중심)")
    for v,e in zip(b_,c_):
        n_=int(((X[col]>=v-1e-9)&(X[col]<=v+1e-9)).sum())
        bar="█"*max(0,int(abs(e)*60))
        P(f"     {v:>6.2f}  {e:>+8.4f}  n={n_:>4}  {'−' if e<0 else '+'}{bar}")
    if col=="정리정돈상태":
        lowmask=X[col]<=3
        P(f"     → ≤3 구간 평균효과 {c_[b_<=3].mean():+.4f} vs ≥4 구간 {c_[b_>=4].mean():+.4f}")

P("\n\n✓ 저장: "+str(REPORT))
