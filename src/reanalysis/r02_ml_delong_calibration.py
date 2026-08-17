# -*- coding: utf-8 -*-
"""r02 — ML 성능 재평가 + DeLong 검정 + 캘리브레이션

(8) RF vs LR AUC 차이 DeLong 검정 + 부트스트랩 CI
(9) Calibration curve + Brier score (SMOTENC 왜곡 확인)
"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, f1_score, brier_score_loss
from sklearn.calibration import calibration_curve
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"; OUT.mkdir(exist_ok=True)
SEED = 42

log = []
def P(s=""):
    print(s); log.append(str(s))

o = pd.read_csv(OUT / "reanalysis_data.csv", encoding="utf-8-sig")
P(f"n = {len(o)},  사고 {o.accident.sum()} ({o.accident.mean()*100:.1f}%)")

VARS_A = ["안전조직수준", "위원회수준", "인증보유"]
VARS_B = ["위험성평가수준", "교육훈련도움", "정리정돈상태", "작업중지권", "작업반장기여"]
VARS_MOD = ["전문지도", "고용노동부감독", "안전보건공단지원"]
BASE = {"공사규모": 2, "발주처": 2, "기성공정률": 3, "공사종류": 7}

def build(with_exposure, with_region):
    X = o.copy()
    parts = []
    for c, b in BASE.items():
        d = pd.get_dummies(X[c], prefix=c, dtype=int).drop(columns=[f"{c}_{b}"], errors="ignore")
        parts.append(d)
    if with_region:
        d = pd.get_dummies(X["지역"], prefix="지역", dtype=int).drop(columns=["지역_1"], errors="ignore")
        parts.append(d)
    num = ["외국인비율"] + (["log종사자수"] if with_exposure else [])
    Xf = pd.concat([X[num + VARS_A + VARS_B + VARS_MOD]] + parts, axis=1)
    return Xf, X["accident"].values

def delong(y, p1, p2):
    """DeLong 검정 (두 상관 ROC 곡선 비교)"""
    def structural(y, p):
        pos, neg = p[y == 1], p[y == 0]
        m, n = len(pos), len(neg)
        # V10, V01
        v10 = np.array([( (pos[i] > neg).sum() + 0.5*(pos[i] == neg).sum() ) / n for i in range(m)])
        v01 = np.array([( (neg[j] < pos).sum() + 0.5*(neg[j] == pos).sum() ) / m for j in range(n)])
        auc = v10.mean()
        return auc, v10, v01
    a1, v10_1, v01_1 = structural(y, p1)
    a2, v10_2, v01_2 = structural(y, p2)
    m, n = (y == 1).sum(), (y == 0).sum()
    S10 = np.cov(np.vstack([v10_1, v10_2]))
    S01 = np.cov(np.vstack([v01_1, v01_2]))
    S = S10/m + S01/n
    var = S[0,0] + S[1,1] - 2*S[0,1]
    if var <= 0:
        return a1, a2, np.nan, np.nan
    zst = (a1 - a2) / np.sqrt(var)
    return a1, a2, zst, 2*(1 - stats.norm.cdf(abs(zst)))

def boot_auc_ci(y, p, B=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    aucs = []
    idx = np.arange(len(y))
    for _ in range(B):
        s = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[s])) < 2: continue
        aucs.append(roc_auc_score(y[s], p[s]))
    return np.percentile(aucs, [2.5, 97.5])

RESULTS = {}
for tag, (we, wr) in {"A. 원논문 (노출량X 지역X)": (False, False),
                      "B. +노출량": (True, False),
                      "C. +노출량+지역": (True, True)}.items():
    X, y = build(we, wr)
    cat_idx = [i for i, c in enumerate(X.columns)
               if X[c].dropna().isin([0, 1]).all()]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    smote = SMOTENC(categorical_features=cat_idx, random_state=SEED)
    rf = ImbPipeline([("sm", smote), ("clf", RandomForestClassifier(random_state=SEED, n_jobs=-1))])
    lr = ImbPipeline([("sm", smote), ("sc", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=3000, random_state=SEED))])
    grid_rf = {"clf__n_estimators": [300], "clf__max_depth": [None, 8, 12],
               "clf__min_samples_leaf": [1, 5, 10]}
    grid_lr = {"clf__C": [0.01, 0.1, 1, 10]}
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    best = {}
    for nm, est, gr in [("RF", rf, grid_rf), ("LR", lr, grid_lr)]:
        gs = GridSearchCV(est, gr, scoring="f1", cv=cv, n_jobs=-1)
        gs.fit(Xtr, ytr); best[nm] = gs.best_estimator_

    pr = {nm: best[nm].predict_proba(Xte)[:, 1] for nm in best}
    P("\n" + "=" * 78); P(f"■ {tag}   (변수 {X.shape[1]}개, test n={len(yte)})"); P("=" * 78)
    P(f"  {'모형':<5} {'AUC':>7} {'95% CI (부트스트랩)':>24} {'F1@0.5':>8} {'Brier':>8}")
    for nm in ("RF", "LR"):
        auc = roc_auc_score(yte, pr[nm]); lo, hi = boot_auc_ci(yte, pr[nm])
        f1 = f1_score(yte, (pr[nm] >= .5).astype(int)); br = brier_score_loss(yte, pr[nm])
        P(f"  {nm:<5} {auc:>7.4f} {f'[{lo:.4f}, {hi:.4f}]':>24} {f1:>8.4f} {br:>8.4f}")
    a1, a2, zst, pval = delong(yte, pr["RF"], pr["LR"])
    P(f"\n  DeLong 검정 (RF vs LR):  ΔAUC = {a1-a2:+.4f},  z = {zst:.3f},  p = {pval:.4f}")
    P(f"  → {'차이 유의' if pval < 0.05 else '★차이 없음 (귀무가설 기각 실패)'}")

    # 캘리브레이션
    P(f"\n  캘리브레이션 (10분위)")
    for nm in ("RF", "LR"):
        ft, mp = calibration_curve(yte, pr[nm], n_bins=5, strategy="quantile")
        dev = np.mean(np.abs(ft - mp))
        P(f"    {nm}: 예측확률 평균 {pr[nm].mean():.3f} vs 실제 발생률 {yte.mean():.3f}  "
          f"| 절대편차 {dev:.3f}  | {'과대추정' if pr[nm].mean() > yte.mean()+.05 else 'OK'}")
    RESULTS[tag] = {"AUC_RF": a1, "AUC_LR": a2, "delong_p": pval}

P("\n" + "=" * 78); P("■ 요약"); P("=" * 78)
P(f"  {'통제변수 세트':<22} {'RF AUC':>8} {'LR AUC':>8} {'ΔAUC':>8} {'DeLong p':>10}")
for k, v in RESULTS.items():
    P(f"  {k:<22} {v['AUC_RF']:>8.4f} {v['AUC_LR']:>8.4f} {v['AUC_RF']-v['AUC_LR']:>+8.4f} {v['delong_p']:>10.4f}")

(OUT / "r02_report.txt").write_text("\n".join(log), encoding="utf-8")
P(f"\n✓ 저장: {OUT/'r02_report.txt'}")
