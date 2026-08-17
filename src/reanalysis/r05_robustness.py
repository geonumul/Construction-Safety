# -*- coding: utf-8 -*-
"""r05 — 건수모형 강건성: alpha 추정 NB2, 영과잉, 준포아송, 심각도 가중, 부트스트랩"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"; BASE = HERE.parent.parent
REPORT = OUT / "r05_report.txt"
log = []
def P(s=""):
    print(s, flush=True); log.append(str(s)); REPORT.write_text("\n".join(log), encoding="utf-8")

VA = ["안전조직수준", "위원회수준", "인증보유"]
VB = ["위험성평가수준", "교육훈련도움", "정리정돈상태", "작업중지권", "작업반장기여"]
VM = ["전문지도", "고용노동부감독", "안전보건공단지원"]
BASEL = {"공사규모": 2, "발주처": 2, "기성공정률": 3, "공사종류": 7}

raw = pd.read_csv(BASE / "data" / "raw_2021.csv", encoding="cp949")
o = pd.read_csv(OUT / "reanalysis_data.csv", encoding="utf-8-sig")
r = raw.loc[~(raw.Q27_3_1.isna() & raw.Q27_3_2.isna() & raw.Q27_3_3.isna())]
r = r.loc[r.Q27_3_3 != 30]; r = r.loc[r.Q6 != 9]
r = r.loc[~(r.Q10.isin([4, 9]) | (r.Q10_1 == 9))]
r = r.loc[r.Q14.notna()]; r = r.loc[r.Q9 != 9]
r = r.loc[~(r[["Q4_1", "Q4_2", "Q4_3", "Q4_4"]] == 99999).any(axis=1)].reset_index(drop=True)
o = o.copy()
o["사고건수"] = (r.Q27_3_1.fillna(0) + r.Q27_3_2.fillna(0) + r.Q27_3_3.fillna(0)).values
# 심각도 가중: 경상1 · 중상3 · 사망10
o["가중건수"] = (r.Q27_3_1.fillna(0) + 3*r.Q27_3_2.fillna(0) + 10*r.Q27_3_3.fillna(0)).values.round().astype(int)

parts = []
for c, b in BASEL.items():
    parts.append(pd.get_dummies(o[c], prefix=c, dtype=int).drop(columns=[f"{c}_{b}"], errors="ignore"))
parts.append(pd.get_dummies(o["지역"], prefix="지역", dtype=int).drop(columns=["지역_1"], errors="ignore"))
ctrl = pd.concat([o[["외국인비율"]]] + parts, axis=1)
ctrl = ctrl.loc[:, ~ctrl.columns.duplicated()]
d = pd.concat([o, ctrl], axis=1); d = d.loc[:, ~d.columns.duplicated()]

def z(X): return (X - X.mean()) / X.std(ddof=0)
BASECOLS = list(ctrl.columns) + VA + VB + VM
KEY = "인증보유×고용노동부감독"
d[KEY] = z(d[["인증보유"]].astype(float))["인증보유"] * z(d[["고용노동부감독"]].astype(float))["고용노동부감독"]
OFF = np.log(o.종사자수.values)
FOCUS = ["인증보유", "정리정돈상태", "위원회수준", KEY]

def report(m, tag, extra=""):
    P(f"\n  ── {tag} ──{extra}")
    P(f"     {'변수':<22} {'beta':>9} {'SE':>8} {'p':>9} {'IRR':>7}")
    for v in FOCUS:
        if v not in m.params.index: continue
        b, se, p = m.params[v], m.bse[v], m.pvalues[v]
        st = "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else "†" if p<.10 else ""
        P(f"     {v:<22} {b:>+9.4f} {se:>8.4f} {p:>9.4f}{st:<3} {np.exp(b):>6.3f}")

P("=" * 82); P("r05 — 건수모형 강건성 검증"); P("=" * 82)
P(f"\n  n={len(o)}  총 사고 {int(o.사고건수.sum())}건  0건 사업장 {int((o.사고건수==0).sum())} ({(o.사고건수==0).mean()*100:.1f}%)")

X_main = sm.add_constant(z(d[BASECOLS].astype(float)), has_constant="add")
X_int = sm.add_constant(z(d[BASECOLS + [KEY]].astype(float)), has_constant="add")

# 1) alpha 추정 NB2
P("\n" + "=" * 82); P("[1] 음이항 NB2 — alpha를 MLE로 추정"); P("=" * 82)
nb_m = sm.NegativeBinomial(o.사고건수, X_main, loglike_method="nb2", offset=OFF).fit(disp=0, maxiter=500)
nb_i = sm.NegativeBinomial(o.사고건수, X_int, loglike_method="nb2", offset=OFF).fit(disp=0, maxiter=500)
P(f"  추정된 alpha = {nb_m.params['alpha']:.4f}  (r04는 1.0으로 고정했었음)")
report(nb_m, "주효과 모형")
report(nb_i, "+ 사전지정 상호작용 H1")

# 2) 준포아송 (과산포 보정 SE)
P("\n" + "=" * 82); P("[2] 준포아송 (과산포 scale 보정)"); P("=" * 82)
qp_m = sm.GLM(o.사고건수, X_main, family=sm.families.Poisson(), offset=OFF).fit(scale="X2")
qp_i = sm.GLM(o.사고건수, X_int, family=sm.families.Poisson(), offset=OFF).fit(scale="X2")
P(f"  추정 scale = {qp_m.scale:.4f}")
report(qp_m, "주효과 모형"); report(qp_i, "+ H1")

# 3) 강건표준오차 (HC1)
P("\n" + "=" * 82); P("[3] 포아송 + 강건표준오차 (HC1) — 분포 가정 완화"); P("=" * 82)
rb_m = sm.GLM(o.사고건수, X_main, family=sm.families.Poisson(), offset=OFF).fit(cov_type="HC1")
rb_i = sm.GLM(o.사고건수, X_int, family=sm.families.Poisson(), offset=OFF).fit(cov_type="HC1")
report(rb_m, "주효과 모형"); report(rb_i, "+ H1")

# 4) 심각도 가중 건수
P("\n" + "=" * 82); P("[4] 심각도 가중 건수 (경상1·중상3·사망10)"); P("=" * 82)
w_m = sm.NegativeBinomial(o.가중건수, X_main, loglike_method="nb2", offset=OFF).fit(disp=0, maxiter=500)
w_i = sm.NegativeBinomial(o.가중건수, X_int, loglike_method="nb2", offset=OFF).fit(disp=0, maxiter=500)
report(w_m, "주효과 모형"); report(w_i, "+ H1")

# 5) 부트스트랩 CI
P("\n" + "=" * 82); P("[5] 부트스트랩 1000회 (NB2, 사례 재표집)"); P("=" * 82)
rng = np.random.default_rng(42)
Xi = X_int.values; yv = o.사고건수.values
cols = list(X_int.columns)
idx_map = {v: cols.index(v) for v in FOCUS}
boot = {v: [] for v in FOCUS}
n = len(yv)
for b in range(1000):
    s = rng.choice(n, n, replace=True)
    try:
        mm = sm.GLM(yv[s], Xi[s], family=sm.families.NegativeBinomial(alpha=nb_m.params["alpha"]),
                    offset=OFF[s]).fit()
        for v, j in idx_map.items(): boot[v].append(mm.params[j])
    except Exception:
        pass
P(f"  성공 {len(boot[FOCUS[0]])}/1000회")
P(f"     {'변수':<22} {'중앙값':>9} {'95% CI':>22} {'0 포함':>8}")
for v in FOCUS:
    a = np.array(boot[v]); lo, hi = np.percentile(a, [2.5, 97.5])
    P(f"     {v:<22} {np.median(a):>+9.4f} {f'[{lo:+.4f}, {hi:+.4f}]':>22} {'예' if lo < 0 < hi else '★아니오':>8}")

P("\n\n✓ 저장: " + str(REPORT))
