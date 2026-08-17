# -*- coding: utf-8 -*-
"""r26 — 투고용 그림 2종 생성 (F1, F3)

F1  이진 결과 vs 재해율 결과의 SHAP 중요도 좌우 비교 (플래그십)
    · 왼쪽: LightGBM binary (사고 발생 여부) — 관행 재현
    · 오른쪽: LightGBM poisson + log(N×기준재해율) offset — r08과 동일 설정·시드
F3  3부문 포레스트 플롯 (건설 개발표본 / 제조·서비스 홀드아웃 / 통합)
    · 수치는 r21/r25 확정치를 그대로 사용 (재계산 아님)

출력: d:/14. Dev Project/Safety Science/00_원고/paper/figures/
"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import lightgbm as lgb, shap

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"figure.dpi": 300, "savefig.bbox": "tight", "font.size": 9})

HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"; BASE = HERE.parent.parent
FIGDIR = Path(r"d:/14. Dev Project/Safety Science/00_원고/paper/figures")

VA=["안전조직수준","위원회수준","인증보유"]; VB=["위험성평가수준","교육훈련도움","정리정돈상태","작업중지권","작업반장기여"]
VM=["전문지도","고용노동부감독","안전보건공단지원"]; BASEL={"공사규모":2,"발주처":2,"기성공정률":3,"공사종류":7}
SEED=42

# ── 데이터 준비: r08과 동일 ──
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
BASE_RATE=y.sum()/N.sum(); INIT=np.log(N*BASE_RATE)
print(f"n={len(y)}, 재해자 {int(y.sum())}, 변수 {X.shape[1]}개")

# ── 영문 라벨 ──
def en(c):
    table={"인증보유":"OHSMS certification","안전조직수준":"Safety organization","위원회수준":"OSH committee",
           "위험성평가수준":"Risk assessment (doc.)","교육훈련도움":"Training helpfulness","정리정돈상태":"Housekeeping",
           "작업중지권":"Right to stop work","작업반장기여":"Foreman contribution","전문지도":"Expert guidance",
           "고용노동부감독":"Labor inspection","안전보건공단지원":"KOSHA support","외국인비율":"Foreign worker share"}
    if c in table: return table[c]
    pre, _, k = c.partition("_")
    pmap={"기성공정률":"Progress stage","공사규모":"Cost class","공사종류":"Project type","발주처":"Client type","지역":"Province"}
    return f"{pmap.get(pre,pre)} {k}"
SAFE=set(VA+VB+VM)

# ── 모형 2개 ──
COMMON=dict(n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=20,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
            min_split_gain=0.0, random_state=SEED, verbose=-1)

m_rate=lgb.LGBMRegressor(objective="poisson", **COMMON)
m_rate.fit(X, y, init_score=INIT, sample_weight=W)
imp_rate=np.abs(shap.TreeExplainer(m_rate).shap_values(X)).mean(0)

ybin=(y>0).astype(int)
m_bin=lgb.LGBMClassifier(objective="binary", **COMMON)
m_bin.fit(X, ybin, sample_weight=W)
sv=shap.TreeExplainer(m_bin).shap_values(X)
if isinstance(sv, list): sv=sv[1]
imp_bin=np.abs(sv).mean(0)

# ── 순위 확인 출력 ──
def show(imp, name):
    order=np.argsort(-imp)
    print(f"\n[{name}] 상위 12")
    for i,j in enumerate(order[:12],1):
        mark="★" if X.columns[j]=="인증보유" else (" " if X.columns[j] in SAFE else " ")
        print(f"  {i:>2} {mark} {X.columns[j]:<16} {imp[j]:.5f}")
    cert_rank=int(np.where(order==X.columns.get_loc("인증보유"))[0][0])+1
    print(f"  → 인증보유 순위: {cert_rank}위 / {len(imp)}개")
    return order, cert_rank
ord_bin, rk_bin = show(imp_bin, "이진(사고 여부)")
ord_rate, rk_rate = show(imp_rate, "재해율(poisson+offset)")
print(f"\nr08 공표치 대조: 인증 mean|SHAP| 재계산 {imp_rate[X.columns.get_loc('인증보유')]:.5f} (공표 0.18308)")

# ── F1: 좌우 비교 ──
ACC, GRAY, DARK = "#1f4e79", "#b0b0b0", "#333333"
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
for ax, imp, order, title in [
        (axes[0], imp_bin, ord_bin, "(a) Binary outcome: any accident (conventional)"),
        (axes[1], imp_rate, ord_rate, "(b) Injury-rate outcome: counts with log-workers offset")]:
    top=order[:12][::-1]
    labels=[en(X.columns[j]) for j in top]
    vals=[imp[j] for j in top]
    cols=[ACC if X.columns[j]=="인증보유" else ("#6a8caf" if X.columns[j] in SAFE else GRAY) for j in top]
    ax.barh(range(len(top)), vals, color=cols, height=0.66)
    for k,j in enumerate(top):
        if X.columns[j]=="인증보유":
            ax.text(vals[k]+max(vals)*0.02, k, "certification", va="center", fontsize=8, color=ACC, style="italic")
    ax.set_yticks(range(len(top))); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("mean |SHAP|"); ax.set_title(title, fontsize=9.5, loc="left")
    ax.spines[["top","right"]].set_visible(False)
cert_bin_rank_txt=f"certification rank: {rk_bin}" ; cert_rate_rank_txt=f"certification rank: {rk_rate}"
axes[0].text(0.97,0.04,cert_bin_rank_txt,transform=axes[0].transAxes,ha="right",fontsize=8,color=DARK)
axes[1].text(0.97,0.04,cert_rate_rank_txt,transform=axes[1].transAxes,ha="right",fontsize=8,color=DARK)
fig.tight_layout()
fig.savefig(FIGDIR/"fig1_shap_binary_vs_rate.png"); plt.close(fig)
print("\n저장: fig1_shap_binary_vs_rate.png")

# ── F3: 포레스트 (확정치 하드코딩 — r21/r25 보고서 값) ──
rows=[("Construction (development sample)", 0.852, 0.733, 0.990, False),
      ("Manufacturing (held-out)",          0.906, 0.784, 1.047, False),
      ("Services (held-out)",               0.867, 0.751, 1.001, False),
      ("Held-out pooled",                   0.886, 0.800, 0.981, True),
      ("All three sectors pooled (I$^2$ = 0%)", 0.875, 0.804, 0.952, True)]
fig, ax = plt.subplots(figsize=(6.8, 3.2))
ypos=list(range(len(rows)))[::-1]
for (label, est, lo, hi, pooled), yy in zip(rows, ypos):
    ax.plot([lo, hi], [yy, yy], color=DARK, lw=1.2)
    if pooled:
        ax.plot(est, yy, marker="D", color="#1f4e79", ms=7)
    else:
        ax.plot(est, yy, marker="s", color="#555555", ms=6)
    ax.text(1.10, yy, f"{est:.3f} [{lo:.3f}, {hi:.3f}]", va="center", fontsize=8, color=DARK)
ax.axvline(1.0, color="#999999", lw=0.9, ls="--")
ax.set_yticks(ypos); ax.set_yticklabels([r[0] for r in rows], fontsize=8.5)
ax.set_xscale("log"); ax.set_xlim(0.68, 1.32)
ax.set_xticks([0.7,0.8,0.9,1.0,1.1,1.2]); ax.set_xticklabels(["0.7","0.8","0.9","1.0","1.1","1.2"])
ax.set_xlabel("Incidence rate ratio, OHSMS certification (log scale)")
ax.spines[["top","right","left"]].set_visible(False); ax.tick_params(left=False)
fig.tight_layout()
fig.savefig(FIGDIR/"fig3_forest_sectors.png"); plt.close(fig)
print("저장: fig3_forest_sectors.png")
