# -*- coding: utf-8 -*-
"""r09 — 조절변수별 '통합' 상호작용 검정

24쌍을 개별 검정하면 다중검정 보정에 걸린다.
대신 조절변수 하나당 '그 조절변수가 8개 안전관리 요인과 맺는 상호작용의 총량'을
단일 통계량으로 정의하면 검정이 3개로 줄고, 각각은 사전 지정된 단일 가설이 된다.

  T(m) = Σ_j mean|SHAP interaction(j, m)|      (j = 독립변수 8개)

라벨 순열로 T(m)의 귀무분포를 만들어 p값을 얻는다.
"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import lightgbm as lgb, shap

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

HERE=Path(__file__).resolve().parent; OUT=HERE/"outputs"; BASE=HERE.parent.parent
REPORT=OUT/"r09_report.txt"; log=[]
def P(s=""):
    print(s,flush=True); log.append(str(s)); REPORT.write_text("\n".join(log),encoding="utf-8")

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
BR=y.sum()/N.sum(); INIT=np.log(N*BR)

PARAMS=dict(objective="poisson",n_estimators=400,learning_rate=0.05,num_leaves=15,
            min_child_samples=20,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,
            reg_lambda=1.0,random_state=SEED,verbose=-1)
def fit(yy):
    m=lgb.LGBMRegressor(**PARAMS); m.fit(X,yy,init_score=INIT,sample_weight=W); return m

IVS=VA+VB
PAIRS=[(a,b) for a in IVS for b in VM]
ii=[(X.columns.get_loc(a),X.columns.get_loc(b)) for a,b in PAIRS]
SUB=300; NPERM=200
rng=np.random.default_rng(SEED); sidx=rng.choice(len(X),SUB,replace=False)

def vec(mm):
    iv=shap.TreeExplainer(mm).shap_interaction_values(X.iloc[sidx])
    return np.array([np.abs(iv[:,a,b]).mean() for a,b in ii])

P("="*86); P("r09 — 조절변수별 통합 상호작용 검정"); P("="*86)
P(f"\n  24쌍 개별검정 → 조절변수 3개에 대한 단일 통계량 검정으로 축약")
P(f"  T(m) = Σ_j mean|SHAP interaction(j, m)|,  j = 안전관리 요인 8개")
P(f"  설정: SHAP 표본 {SUB}행, 라벨 순열 {NPERM}회\n")

obs=vec(fit(y))
null=np.zeros((NPERM,len(PAIRS)))
for b in range(NPERM):
    null[b]=vec(fit(rng.permutation(y)))
    if (b+1)%40==0: P(f"    {b+1}/{NPERM}회")
np.save(OUT/"r09_null_matrix.npy", null)

# 조절변수별 합계
P("\n"+"="*86); P("[조절변수별 통합 검정]"); P("="*86)
P(f"\n  {'조절변수':<16} {'관측 T':>10} {'귀무 평균':>10} {'귀무 95%':>10} {'순열 p':>9}")
rows=[]
for m_ in VM:
    k=[i for i,(a,b) in enumerate(PAIRS) if b==m_]
    to=obs[k].sum(); tn=null[:,k].sum(1)
    pv=(np.sum(tn>=to)+1)/(NPERM+1)
    st="**" if pv<.01 else "*" if pv<.05 else "†" if pv<.10 else ""
    P(f"  {m_:<16} {to:>10.5f} {tn.mean():>10.5f} {np.percentile(tn,95):>10.5f} {pv:>9.4f}{st}")
    rows.append((m_,to,tn.mean(),pv))

# 전체 검정
P("\n"+"="*86); P("[전체 검정] 조절효과가 조금이라도 존재하는가"); P("="*86)
to=obs.sum(); tn=null.sum(1); pv=(np.sum(tn>=to)+1)/(NPERM+1)
P(f"\n  T_all = {to:.5f}  |  귀무 평균 {tn.mean():.5f}, 95분위 {np.percentile(tn,95):.5f}")
P(f"  순열 p = {pv:.4f}   → {'★조절효과 존재' if pv<.05 else '조절효과 근거 부족'}")

# 독립변수별 합계 (참고)
P("\n"+"="*86); P("[참고] 안전관리 요인별 통합 (어느 요인이 조절받는가)"); P("="*86)
P(f"\n  {'요인':<16} {'관측 T':>10} {'귀무 평균':>10} {'순열 p':>9}")
for j in IVS:
    k=[i for i,(a,b) in enumerate(PAIRS) if a==j]
    to_=obs[k].sum(); tn_=null[:,k].sum(1)
    pv_=(np.sum(tn_>=to_)+1)/(NPERM+1)
    st="**" if pv_<.01 else "*" if pv_<.05 else "†" if pv_<.10 else ""
    P(f"  {j:<16} {to_:>10.5f} {tn_.mean():>10.5f} {pv_:>9.4f}{st}")

pd.DataFrame(rows,columns=["조절변수","관측T","귀무평균","순열p"]).to_csv(
    OUT/"t5_aggregate_interaction.csv",index=False,encoding="utf-8-sig")
P("\n\n✓ 저장: "+str(REPORT))
