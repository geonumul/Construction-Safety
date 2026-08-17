# -*- coding: utf-8 -*-
"""r29 — 사양 곡선 원척도 재계산 + 투고용 그림 재생성 (4차 모의 심사 대응)

변경점 (r12 대비):
  · 초점 변수 원척도 (z 표준화 제거) → IRR이 본문(0.71)과 같은 스케일
  · 완전통제에 hz 포함 → 주 분석 사양이 곡선 안에 존재
  · 그림 영문 라벨, em dash 제거, dark(p<.05)/light(p<.10)/grey(그 외)
격자: 2 분포(NB/Poisson) × 2 가중 × 2 지역 × 2 노출량 × 2 통제 = 32
"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"; BASE = HERE.parent.parent
FIGDIR = Path(r"d:/14. Dev Project/Safety Science/00_원고/paper/figures")
def rd(p):
    for enc in ("cp949","utf-8-sig"):
        try: return pd.read_csv(p, encoding=enc, low_memory=False)
        except: continue
def num(s): return pd.to_numeric(s, errors="coerce")

VA=["안전조직수준","위원회수준","인증보유"]; VB=["위험성평가수준","교육훈련도움","정리정돈상태","작업중지권","작업반장기여"]
VM=["전문지도","고용노동부감독","안전보건공단지원"]; BASEL={"공사규모":2,"발주처":2,"기성공정률":3,"공사종류":7}

raw = rd(BASE/"data"/"raw_2021.csv"); o = pd.read_csv(OUT/"reanalysis_data.csv", encoding="utf-8-sig")
r = raw.loc[~(num(raw.Q27_3_1).isna()&num(raw.Q27_3_2).isna()&num(raw.Q27_3_3).isna())]
r = r.loc[num(r.Q27_3_3)!=30]; r = r.loc[num(r.Q6)!=9]
r = r.loc[~(num(r.Q10).isin([4,9])|(num(r.Q10_1)==9))]; r = r.loc[r.Q14.notna()]; r = r.loc[num(r.Q9)!=9]
r = r.loc[~(r[["Q4_1","Q4_2","Q4_3","Q4_4"]].apply(num)==99999).any(axis=1)].reset_index(drop=True)
o = o.copy()
o["사고건수"] = (num(r.Q27_3_1).fillna(0)+num(r.Q27_3_2).fillna(0)+num(r.Q27_3_3).fillna(0)).values
o["WT2"] = num(r.WT2).values
q13=[c for c in r.columns if c.startswith("Q13_")]
Hc=r[q13].apply(num).replace(999,np.nan); o["hz"]=Hc.where((Hc>=1)&(Hc<=5)).mean(axis=1).values

dum={c:pd.get_dummies(o[c],prefix=c,dtype=int).drop(columns=[f"{c}_{b}"],errors="ignore") for c,b in BASEL.items()}
reg=pd.get_dummies(o["지역"],prefix="지역",dtype=int).drop(columns=["지역_1"],errors="ignore")
d=pd.concat([o]+list(dum.values())+[reg],axis=1); d=d.loc[:,~d.columns.duplicated()]
N=o.종사자수.values.astype(float)
mid=o.기성공정률.map({1:.05,2:.20,3:.40,4:.60,5:.80,6:.95}).values
Ycnt=o.사고건수; W1=np.ones(len(o)); W2=o.WT2.values
FULLC=["외국인비율","hz"]+sum([list(v.columns) for v in dum.values()],[])+[x for x in VA if x!="인증보유"]+VB+VM
MINC=list(dum["공사규모"].columns)+list(dum["기성공정률"].columns)

rows=[]
for fam_nm,fam in [("NB",sm.families.NegativeBinomial(alpha=1.0)),("Poisson",sm.families.Poisson())]:
    for w_nm,w in [("unweighted",W1),("WT2",W2)]:
        for rg_nm,rg_cols in [("noRegion",[]),("region",list(reg.columns))]:
            for off_nm,off,drop_prog in [("logN",np.log(N),False),("person-time",np.log(N*mid),True)]:
                for ct_nm,ct in [("full",FULLC),("minimal",MINC)]:
                    cols=[c for c in ct+rg_cols if not (drop_prog and c.startswith("기성공정률"))]
                    cols=list(dict.fromkeys(cols))+["인증보유"]
                    X=sm.add_constant(d[cols].astype(float),has_constant="add")   # 원척도
                    try:
                        m=sm.GLM(Ycnt,X,family=fam,offset=off,var_weights=w).fit(scale="X2")
                        rows.append((fam_nm,w_nm,rg_nm,off_nm,ct_nm,
                                     np.exp(m.params["인증보유"]),m.pvalues["인증보유"]))
                    except Exception: pass
sc=pd.DataFrame(rows,columns=["family","weight","region","offset","controls","IRR","p"])
sc.to_csv(OUT/"t6_spec_curve_v2_raw.csv",index=False,encoding="utf-8-sig")
print(f"사양 {len(sc)}개 (원척도)")
print(f"IRR 중앙값 {sc.IRR.median():.3f}  범위 [{sc.IRR.min():.3f}, {sc.IRR.max():.3f}]")
print(f"보호 방향(IRR<1): {int((sc.IRR<1).sum())}/{len(sc)}")
print(f"p<0.05: {int((sc.p<.05).sum())}/{len(sc)}   p<0.10: {int((sc.p<.10).sum())}/{len(sc)}")
print("가장 약한 5개:")
for _,x in sc.sort_values('p',ascending=False).head(5).iterrows():
    print(f"  {x.family:<8}{x.weight:<11}{x.region:<9}{x.offset:<12}{x.controls:<8} IRR {x.IRR:.3f} p={x.p:.3f}")

# ── 그림 ──
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"figure.dpi":300,"savefig.bbox":"tight","font.size":9})
s=sc.sort_values("IRR").reset_index(drop=True)
cols=["#1f4e79" if p<.05 else "#7ea6cc" if p<.10 else "#b8b8b8" for p in s.p]
fig,ax=plt.subplots(figsize=(7.6,3.6))
ax.scatter(range(len(s)),s.IRR,c=cols,s=34,zorder=3)
ax.axhline(1.0,color="#666666",lw=1.0,ls="--")
ax.axhline(s.IRR.median(),color="#1f4e79",lw=0.8,ls=":")
ax.text(0.5,0.06,
        f"darker: p<0.05 ({int((s.p<.05).sum())}/{len(s)})   lighter: p<0.10   grey: p>=0.10\n"
        f"median IRR = {s.IRR.median():.3f}, protective direction in {int((s.IRR<1).sum())}/{len(s)}",
        transform=ax.transAxes,fontsize=8,va="bottom")
ax.set_xlabel("Model specification (sorted by IRR)")
ax.set_ylabel("IRR: OHSMS certification")
ax.set_ylim(min(0.45,s.IRR.min()-0.05),1.05)
ax.spines[["top","right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIGDIR/"fig1_spec_curve.png"); plt.close(fig)
print("그림 저장: fig1_spec_curve.png (원척도)")
