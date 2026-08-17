# -*- coding: utf-8 -*-
"""r10 — 인증 효과 심층 검증 (논문의 중심 발견을 모든 각도에서 두드림)

(1) 인증 분해: KOSHA-MS vs ISO 45001 vs 둘 다 — 같은 방향인가
(2) 공변량 균형 진단 (SMD) — 인증군/비인증군이 애초에 얼마나 다른가
(3) 지역 클러스터 강건표준오차
(4) E-value — 미관측 교란이 얼마나 강해야 이 결과가 사라지는가
(5) 공사규모 층별 인증 효과 — 어디서 효과가 나는가 (정책 함의)
(6) 지역 잭나이프 — 특정 지역이 결과를 끌고 가는가
(7) 대안 노출량 (종사자수 × 공정률 중앙값) — offset 정의에 강건한가
"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"; BASE = HERE.parent.parent
REPORT = OUT / "r10_report.txt"; log = []
def P(s=""):
    print(s, flush=True); log.append(str(s)); REPORT.write_text("\n".join(log), encoding="utf-8")

VA = ["안전조직수준", "위원회수준", "인증보유"]
VB = ["위험성평가수준", "교육훈련도움", "정리정돈상태", "작업중지권", "작업반장기여"]
VM = ["전문지도", "고용노동부감독", "안전보건공단지원"]
BASEL = {"공사규모": 2, "발주처": 2, "기성공정률": 3, "공사종류": 7}

# ── 자료 재구성 ──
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
o["WT2"] = pd.to_numeric(r.WT2, errors="coerce").values
o["KOSHA_MS"] = (r.Q12_1 == 1).astype(int).values
o["ISO45001"] = (r.Q12_2 == 1).astype(int).values

parts = [pd.get_dummies(o[c], prefix=c, dtype=int).drop(columns=[f"{c}_{b}"], errors="ignore")
         for c, b in BASEL.items()]
parts.append(pd.get_dummies(o["지역"], prefix="지역", dtype=int).drop(columns=["지역_1"], errors="ignore"))
ctrl = pd.concat([o[["외국인비율"]]] + parts, axis=1); ctrl = ctrl.loc[:, ~ctrl.columns.duplicated()]
d = pd.concat([o, ctrl], axis=1); d = d.loc[:, ~d.columns.duplicated()]
def z(X): return (X - X.mean()) / X.std(ddof=0)
COLS = list(ctrl.columns) + VA + VB + VM
OFF = np.log(o.종사자수.values)
W = o.WT2.values
Y = o.사고건수

def nb(cols, data=None, yy=None, off=None, w=None, cov=None, groups=None):
    dd = d if data is None else data
    X = sm.add_constant(z(dd[cols].astype(float)), has_constant="add")
    kw = {}
    if cov == "cluster":
        kw = dict(cov_type="cluster", cov_kwds={"groups": groups})
    return sm.GLM(Y if yy is None else yy, X, family=sm.families.NegativeBinomial(alpha=1.0),
                  offset=OFF if off is None else off,
                  var_weights=W if w is None else w).fit(scale="X2", **kw)

def line(m, v, tag=""):
    b, se, p = m.params[v], m.bse[v], m.pvalues[v]
    st = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "†" if p < .10 else ""
    lo, hi = np.exp(b - 1.96*se), np.exp(b + 1.96*se)
    P(f"     {tag or v:<26} IRR {np.exp(b):>6.3f} [{lo:.3f}, {hi:.3f}]  p={p:.4f}{st}")

P("=" * 84); P("r10 — 인증 효과 심층 검증"); P("=" * 84)
P(f"\n  n={len(o)}  KOSHA-MS {int(o.KOSHA_MS.sum())} / ISO45001 {int(o.ISO45001.sum())} / "
  f"둘다 {int((o.KOSHA_MS & o.ISO45001).sum())} / 하나이상 {int(o.인증보유.sum())}")

# ── (1) 인증 분해 ──
P("\n" + "=" * 84); P("[1] 인증 종류 분해 — 같은 방향이면 결과가 특정 인증의 우연이 아님"); P("=" * 84)
d2 = d.copy()
d2["KOSHA_only"] = ((o.KOSHA_MS == 1) & (o.ISO45001 == 0)).astype(int)
d2["ISO_only"] = ((o.KOSHA_MS == 0) & (o.ISO45001 == 1)).astype(int)
d2["Both"] = ((o.KOSHA_MS == 1) & (o.ISO45001 == 1)).astype(int)
P(f"\n  구성: KOSHA만 {int(d2.KOSHA_only.sum())} / ISO만 {int(d2.ISO_only.sum())} / 둘다 {int(d2.Both.sum())}")
cols3 = [c for c in COLS if c != "인증보유"] + ["KOSHA_only", "ISO_only", "Both"]
m3 = nb(cols3, data=d2)
P("")
for v in ["KOSHA_only", "ISO_only", "Both"]:
    line(m3, v)

# ── (2) 공변량 균형 ──
P("\n" + "=" * 84); P("[2] 공변량 균형 (표준화평균차 SMD) — |SMD|>0.25 는 불균형 신호"); P("=" * 84)
D_ = o.인증보유.values
P(f"\n  {'공변량':<18} {'인증군 평균':>10} {'비인증군':>10} {'SMD':>8}")
bad = 0
for c in ["log종사자수", "외국인비율"] + VB + [x for x in VA if x != "인증보유"] + VM + \
        [f"공사규모_{k}" for k in (1, 3)] + [f"기성공정률_{k}" for k in (1, 2)]:
    if c not in d.columns: continue
    v = d[c].astype(float)
    m1_, m0_ = v[D_ == 1].mean(), v[D_ == 0].mean()
    sd = np.sqrt((v[D_ == 1].var() + v[D_ == 0].var()) / 2)
    smd = (m1_ - m0_) / sd if sd > 0 else 0
    flag = " ◀불균형" if abs(smd) > 0.25 else ""
    if abs(smd) > 0.25: bad += 1
    P(f"  {c:<18} {m1_:>10.3f} {m0_:>10.3f} {smd:>+8.3f}{flag}")
P(f"\n  |SMD|>0.25: {bad}개 → 회귀·성향점수로 보정된 상태의 결과임을 명시할 것")

# ── (3) 지역 클러스터 SE ──
P("\n" + "=" * 84); P("[3] 지역(17개 시도) 클러스터 강건표준오차"); P("=" * 84)
mc = nb(COLS, cov="cluster", groups=o.지역.values)
P("")
line(mc, "인증보유", "인증보유 (클러스터 SE)")
line(mc, "정리정돈상태", "정리정돈상태 (클러스터 SE)")

# ── (4) E-value ──
P("\n" + "=" * 84); P("[4] E-value — 이 결과를 지우려면 미관측 교란이 얼마나 강해야 하나"); P("=" * 84)
m_main = nb(COLS)
irr = np.exp(m_main.params["인증보유"])
hi_ci = np.exp(m_main.params["인증보유"] + 1.96 * m_main.bse["인증보유"])
def evalue(rr):
    rr = 1/rr if rr < 1 else rr
    return rr + np.sqrt(rr * (rr - 1))
P(f"\n  IRR = {irr:.3f} (95% CI 상한 {hi_ci:.3f})")
P(f"  점추정 E-value  = {evalue(irr):.3f}")
P(f"  CI 상한 E-value = {evalue(hi_ci):.3f}")
P(f"  → 미관측 교란이 처치·결과 양쪽과 RR {evalue(irr):.2f} 이상으로 연관되어야 점추정이 사라짐")
P(f"    (VanderWeele & Ding 2017, Ann Intern Med — 인용 확보 필요)")

# ── (5) 규모 층별 ──
P("\n" + "=" * 84); P("[5] 공사규모 층별 인증 효과"); P("=" * 84)
lab = {1: "소규모 50~120억", 2: "중규모 120~800억", 3: "대규모 800억+"}
P("")
for k in (1, 2, 3):
    mask = (o.공사규모 == k).values
    sub = d.loc[mask]
    cols_s = [c for c in COLS if not c.startswith("공사규모") and sub[c].std() > 0]
    Xs = sm.add_constant(z(sub[cols_s].astype(float)), has_constant="add")
    ms = sm.GLM(Y[mask], Xs, family=sm.families.NegativeBinomial(alpha=1.0),
                offset=OFF[mask], var_weights=W[mask]).fit(scale="X2")
    b, se, p = ms.params["인증보유"], ms.bse["인증보유"], ms.pvalues["인증보유"]
    st = "*" if p < .05 else "†" if p < .10 else ""
    P(f"  {lab[k]:<18} n={mask.sum():>4} 사고 {int(Y[mask].sum()):>4}건  "
      f"IRR {np.exp(b):.3f} [{np.exp(b-1.96*se):.3f}, {np.exp(b+1.96*se):.3f}]  p={p:.4f}{st}")
# 상호작용 검정
d3 = d.copy()
d3["인증×소규모"] = d3["인증보유"] * d3["공사규모_1"]
d3["인증×대규모"] = d3["인증보유"] * d3["공사규모_3"]
mi = nb(COLS + ["인증×소규모", "인증×대규모"], data=d3)
P(f"\n  이질성 검정: 인증×소규모 p={mi.pvalues['인증×소규모']:.3f}, "
  f"인증×대규모 p={mi.pvalues['인증×대규모']:.3f}")
P(f"  → {'층간 차이 유의하지 않음: 전 규모에서 동질적 효과로 보고' if min(mi.pvalues['인증×소규모'], mi.pvalues['인증×대규모'])>0.05 else '층간 차이 존재'}")

# ── (6) 지역 잭나이프 ──
P("\n" + "=" * 84); P("[6] 지역 잭나이프 — 한 지역씩 빼고 재적합"); P("=" * 84)
irrs = []
for g in sorted(o.지역.unique()):
    mask = (o.지역 != g).values
    sub = d.loc[mask]
    cols_j = [c for c in COLS if sub[c].std() > 0]
    Xs = sm.add_constant(z(sub[cols_j].astype(float)), has_constant="add")
    mj = sm.GLM(Y[mask], Xs, family=sm.families.NegativeBinomial(alpha=1.0),
                offset=OFF[mask], var_weights=W[mask]).fit(scale="X2")
    irrs.append((g, np.exp(mj.params["인증보유"]), mj.pvalues["인증보유"]))
vals = [x[1] for x in irrs]
P(f"\n  17개 재적합 IRR 범위: [{min(vals):.3f}, {max(vals):.3f}]  (전체 {irr:.3f})")
worst = max(irrs, key=lambda x: x[1])
P(f"  가장 약해지는 경우: 지역 {worst[0]} 제외 시 IRR {worst[1]:.3f} (p={worst[2]:.4f})")
P(f"  IRR<1 유지: {sum(v < 1 for v in vals)}/17,  p<0.05 유지: {sum(x[2] < .05 for x in irrs)}/17")

# ── (7) 대안 노출량 ──
P("\n" + "=" * 84); P("[7] 대안 노출량: 종사자수 × 공정률 중앙값 (근사 person-time)"); P("=" * 84)
mid = o.기성공정률.map({1: .05, 2: .20, 3: .40, 4: .60, 5: .80, 6: .95}).values
off2 = np.log(o.종사자수.values * mid)
cols7 = [c for c in COLS if not c.startswith("기성공정률")]   # 공정률은 노출량으로 이동
m7 = nb(cols7, off=off2)
P("")
line(m7, "인증보유", "인증보유 (person-time offset)")
line(m7, "정리정돈상태", "정리정돈상태 (person-time offset)")

# ── 종합 ──
P("\n" + "=" * 84); P("■ 종합: 인증 효과 강건성 스코어카드"); P("=" * 84)
P("""
  검정                          결과
  ─────────────────────────────────────────────
  기본 (WT2 가중 음이항)         r07 참조: IRR 0.846, p=0.032
  인증 종류 분해                 [1] 참조
  지역 클러스터 SE               [3] 참조
  E-value                       [4] 참조
  규모 층별 + 이질성             [5] 참조
  지역 잭나이프 17회             [6] 참조
  대안 노출량                   [7] 참조
""")
P("✓ 저장: " + str(REPORT))
