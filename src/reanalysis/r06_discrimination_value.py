# -*- coding: utf-8 -*-
"""r06 — AUC 0.70이 '찍은 것'인가에 답하기 위한 정량 근거

(1) 우연(AUC=0.5) 대비 검정
(2) 분위별 포착률·향상도(lift) — 감독 표적화 관점의 실무 가치
(3) 무작위 표적화 대비 절감 효과
"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"; REPORT = OUT / "r06_report.txt"
log = []
def P(s=""):
    print(s, flush=True); log.append(str(s)); REPORT.write_text("\n".join(log), encoding="utf-8")

o = pd.read_csv(OUT / "reanalysis_data.csv", encoding="utf-8-sig")
VA = ["안전조직수준","위원회수준","인증보유"]
VB = ["위험성평가수준","교육훈련도움","정리정돈상태","작업중지권","작업반장기여"]
VM = ["전문지도","고용노동부감독","안전보건공단지원"]
BASEL = {"공사규모":2,"발주처":2,"기성공정률":3,"공사종류":7}

parts = [pd.get_dummies(o[c], prefix=c, dtype=int).drop(columns=[f"{c}_{b}"], errors="ignore")
         for c, b in BASEL.items()]
parts.append(pd.get_dummies(o["지역"], prefix="지역", dtype=int).drop(columns=["지역_1"], errors="ignore"))
X = pd.concat([o[["외국인비율","log종사자수"]+VA+VB+VM]] + parts, axis=1)
X = X.loc[:, ~X.columns.duplicated()]
y = o.accident.values
P("=" * 84); P("r06 — 판별력의 실무적 가치 정량화"); P("=" * 84)
P(f"\n  n={len(y)}  사고발생 {y.sum()}개 ({y.mean()*100:.1f}%)  변수 {X.shape[1]}개")

# ── 교차검증 out-of-fold 예측 (표본 전체 활용) ──
cv = StratifiedKFold(5, shuffle=True, random_state=42)
oof = {"RF": np.zeros(len(y)), "LR": np.zeros(len(y))}
for tr, te in cv.split(X, y):
    rf = RandomForestClassifier(n_estimators=500, max_depth=8, min_samples_leaf=10,
                                random_state=42, n_jobs=-1).fit(X.iloc[tr], y[tr])
    oof["RF"][te] = rf.predict_proba(X.iloc[te])[:, 1]
    lr = Pipeline([("s", StandardScaler()), ("m", LogisticRegression(max_iter=3000, C=1.0))])
    lr.fit(X.iloc[tr], y[tr])
    oof["LR"][te] = lr.predict_proba(X.iloc[te])[:, 1]

# ── (1) 우연 대비 ──
P("\n" + "=" * 84); P("[1] 우연(AUC=0.5) 대비 — '찍은 것'인가"); P("=" * 84)
rng = np.random.default_rng(42)
for nm, p_ in oof.items():
    auc = roc_auc_score(y, p_)
    b = [roc_auc_score(y[s], p_[s]) for s in
         (rng.choice(len(y), len(y), replace=True) for _ in range(2000))
         if len(np.unique(y[s])) > 1]
    lo, hi = np.percentile(b, [2.5, 97.5])
    # Mann-Whitney U 로 AUC != 0.5 검정
    u, pv = stats.mannwhitneyu(p_[y == 1], p_[y == 0], alternative="greater")
    P(f"\n  {nm}  AUC = {auc:.4f}   95% CI [{lo:.4f}, {hi:.4f}]")
    P(f"      우연(0.5) 대비 검정: Mann-Whitney U, p = {pv:.3e}")
    P(f"      → CI 하한 {lo:.3f} 이 0.5를 {'상회. 우연 아님' if lo > .5 else '포함. 판단 보류'}")

# ── (2) 분위별 포착률 ──
P("\n" + "=" * 84); P("[2] 위험도 상위 X% 를 점검할 때의 포착률 (감독 표적화)"); P("=" * 84)
P("\n  해석: '전체 사업장을 위험도순으로 줄 세워 상위 X%만 점검하면,")
P("        실제 사고가 난 사업장 중 몇 %를 잡아내는가'\n")
for nm, p_ in oof.items():
    order = np.argsort(-p_)
    P(f"  [{nm}]")
    P(f"    {'점검비율':>8} {'점검수':>7} {'포착 사고현장':>13} {'포착률':>8} {'무작위대비':>10} {'점검당 적발률':>13}")
    for frac in (0.10, 0.20, 0.30, 0.50):
        k = int(len(y) * frac)
        sel = order[:k]
        cap = y[sel].sum()
        rate = cap / y.sum()
        lift = rate / frac
        prec = cap / k
        P(f"    {frac*100:>7.0f}% {k:>7} {cap:>10}/{y.sum()} {rate*100:>7.1f}% {lift:>9.2f}배 {prec*100:>12.1f}%")
    P()

# ── (3) 실무 환산 ──
P("=" * 84); P("[3] 행정력 절감 환산"); P("=" * 84)
best = "RF" if roc_auc_score(y, oof["RF"]) >= roc_auc_score(y, oof["LR"]) else "LR"
p_ = oof[best]; order = np.argsort(-p_)
P(f"\n  기준 모형: {best}  (AUC {roc_auc_score(y, p_):.4f})")
target = 0.5
cum = np.cumsum(y[order])
need_model = int(np.searchsorted(cum, y.sum() * target) + 1)
need_random = int(len(y) * target)
P(f"\n  전체 사고발생 현장의 {target*100:.0f}%를 찾아내려면")
P(f"    무작위 점검:  {need_random:>5}개 사업장 점검 필요")
P(f"    모형 기반  :  {need_model:>5}개 사업장 점검 필요")
P(f"    → 점검 대상 {(1 - need_model/need_random)*100:.1f}% 절감 "
  f"({need_random - need_model}개 사업장)")

P("\n  참고 벤치마크")
P("    Oguz Erkal et al.(2024) JCEM  건설 프로젝트 ML  AUC 0.69~0.79")
P("    → 본 연구 0.70~0.72 는 해당 분야 보고 범위 내")

P("\n\n✓ 저장: " + str(REPORT))
