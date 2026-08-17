# -*- coding: utf-8 -*-
"""r01 — 재분석: 전처리 수정 + 추론 회귀

원본 src/ 는 건드리지 않는다. raw_2021.csv 에서 다시 시작한다.

수정 내용
  (1) Q4_* 의 99999(무응답 코드) → 결측 처리 후 제외         n=1375 → 1372
  (2) log(전체 종사자수) 를 노출량 통제변수로 추가
  (3) 지역(SQ3 17개 시도) 통제 포함/미포함 병렬 실행
  (4) 외국인비율 계수의 지역 통제 전후 변화 비교
  (5) 상호작용 24개를 M4+단일항으로 개별 검정 + BH(FDR) 보정
  (6) 전문지도 × 공사규모 상호작용 (시행령 §59 법정 의무 경계)
  (7) 공사규모 층별 분석
"""
import sys, io, json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

BASE = Path(__file__).resolve().parent.parent.parent
RAW = BASE / "data" / "raw_2021.csv"
OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

VARS_A = ["안전조직수준", "위원회수준", "인증보유"]
VARS_B = ["위험성평가수준", "교육훈련도움", "정리정돈상태", "작업중지권", "작업반장기여"]
VARS_MOD = ["전문지도", "고용노동부감독", "안전보건공단지원"]
BASELINES = {"공사규모": 2, "발주처": 2, "기성공정률": 3, "공사종류": 7}
REGION_BASE = 1  # 서울

log = []
def P(s=""):
    print(s)
    log.append(str(s))


# ============================================================
# §1 표본 선정 (원본 재현 + 99999 수정)
# ============================================================
P("=" * 78); P("§1. 표본 선정"); P("=" * 78)

df = pd.read_csv(RAW, encoding="cp949")
P(f"  0. 원자료 ................................. {len(df):>5d}")

df = df.loc[~(df["Q27_3_1"].isna() & df["Q27_3_2"].isna() & df["Q27_3_3"].isna())]
P(f"  1. 종속변수 무응답 제거 .................... {len(df):>5d}")
df = df.loc[df["Q27_3_3"] != 30]
P(f"  2. 종속변수 이상치 제거 .................... {len(df):>5d}")
df = df.loc[df["Q6"] != 9]
P(f"  3. 안전조직 무응답 제거 .................... {len(df):>5d}")
df = df.loc[~(df["Q10"].isin([4, 9]) | (df["Q10_1"] == 9))]
P(f"  4. 위원회 무응답·불명 제거 ................. {len(df):>5d}")
df = df.loc[df["Q14"].notna()]
P(f"  5. 위험성평가 미응답 제거 .................. {len(df):>5d}")
df = df.loc[df["Q9"] != 9]
P(f"  6. 전문지도 무응답 제거 .................... {len(df):>5d}   <- 원본 종료점")
assert len(df) == 1375, f"원본 재현 실패: {len(df)}"

# ★수정 (1): Q4 계열 99999 = 무응답 코드
n_before = len(df)
bad = (df[["Q4_1", "Q4_2", "Q4_3", "Q4_4"]] == 99999).any(axis=1)
P(f"\n  ★7. 종사자수 문항 무응답(99999) 제거 ....... {n_before - bad.sum():>5d}   ({bad.sum()}개 제거)")
P(f"      제거 사례의 외국인비율은 99999/99999*100 = 100%로 잘못 계산되어 있었음")
df = df.loc[~bad].reset_index(drop=True)
N = len(df)
P(f"\n  ✓ 재분석 표본 확정: {N}")


# ============================================================
# §2 변수 구성
# ============================================================
o = pd.DataFrame(index=df.index)
o["accident"] = ((df["Q27_3_1"].fillna(0) + df["Q27_3_2"].fillna(0) + df["Q27_3_3"].fillna(0)) >= 1).astype(int)

o["안전조직수준"] = ((df["Q6"] == 1) | (df["Q7_1"] == 1)).astype(int)
o["위원회수준"] = ((df["Q10"].isin([1, 2])) & (df["Q10_1"] == 1)).astype(int)
o["인증보유"] = ((df["Q12_1"] == 1) | (df["Q12_2"] == 1)).astype(int)

def _risk(r):
    if r["Q14"] == 1: return 0
    if r["Q14"] in (2, 3):
        if r["Q14_2_2"] == 1: return 2
        if r["Q14_2_2"] == 2: return 1
    return np.nan
o["위험성평가수준"] = df.apply(_risk, axis=1)
o["교육훈련도움"] = df["Q16_10"].astype(int)
o["정리정돈상태"] = df["Q16_14"].astype(int)
o["작업중지권"] = df["Q16_17"].astype(int)
o["작업반장기여"] = df["Q17_4"].astype(int)

o["전문지도"] = (df["Q9"] == 1).astype(int)
o["고용노동부감독"] = (df["Q30"] == 1).astype(int)
o["안전보건공단지원"] = (df["Q31"] == 1).astype(int)

o["공사규모"] = df["SQ2"].map({1: 1, 2: 2, 3: 3, 4: 3})
o["발주처"] = df["Q1_4"].map({1: 1, 2: 1, 3: 2, 4: 3, 5: 3})
o["기성공정률"] = df["Q1_5"].astype(int)
o["공사종류"] = df["Q2"].map({1:1, 2:2, 3:3, 4:4, 5:4, 6:5, 7:5, 8:5, 9:6, 10:6, 11:7, 12:7})
o["외국인비율"] = (df["Q4_3"].astype(float) / df["Q4_1"].astype(float) * 100).round(2)

# ★수정 (2) 노출량
o["종사자수"] = df["Q4_1"].astype(float)
o["log종사자수"] = np.log(o["종사자수"])
# ★수정 (3) 지역
o["지역"] = df["SQ3"].astype(int)

assert o.isna().sum().sum() == 0, o.isna().sum()[lambda s: s > 0]

P(f"\n  종속변수: 발생 {o.accident.sum()} ({o.accident.mean()*100:.1f}%) / 미발생 {(1-o.accident).sum()}")
P(f"  외국인비율: mean={o.외국인비율.mean():.2f}  max={o.외국인비율.max():.1f}   (수정 전 max=100.0, 3건이 무응답코드)")
P(f"  종사자수: median={o.종사자수.median():.0f}  max={o.종사자수.max():.0f}  왜도 {o.종사자수.skew():.2f} → log 후 {o.log종사자수.skew():.2f}")
o.to_csv(OUT / "reanalysis_data.csv", index=False, encoding="utf-8-sig")


# ============================================================
# §3 설계행렬
# ============================================================
def dummies(data, col, base):
    d = pd.get_dummies(data[col], prefix=col, dtype=int)
    return d.drop(columns=[f"{col}_{base}"], errors="ignore")

D = o.copy()
dum = []
for c, b in BASELINES.items():
    dd = dummies(D, c, b); dum += list(dd.columns); D = pd.concat([D, dd], axis=1)
reg = dummies(D, "지역", REGION_BASE); REG_COLS = list(reg.columns)
D = pd.concat([D, reg], axis=1)

CTRL_BASE = dum + ["외국인비율"]
CTRL_EXP = CTRL_BASE + ["log종사자수"]          # 노출량 추가
CTRL_FULL = CTRL_EXP + REG_COLS                 # 지역까지

y = D["accident"].astype(float)

def z(X):
    return (X - X.mean()) / X.std(ddof=0)

def fit(cols, data=D, yy=None):
    X = z(data[cols].astype(float))
    X = sm.add_constant(X, has_constant="add")
    return sm.Logit(yy if yy is not None else data["accident"].astype(float), X).fit(disp=False, maxiter=300)

def mcf(m, yy):
    p = yy.mean()
    ll0 = len(yy) * (p*np.log(p) + (1-p)*np.log(1-p))
    return 1 - m.llf / ll0


# ============================================================
# §4 위계 회귀 — 통제변수 세트 3종 비교
# ============================================================
P("\n" + "=" * 78); P("§4. 위계적 로지스틱 회귀 (통제변수 세트별)"); P("=" * 78)

SETS = {
    "A. 원논문 통제(규모·발주처·공정률·종류·외국인)": CTRL_BASE,
    "B. + log(종사자수)": CTRL_EXP,
    "C. + log(종사자수) + 지역": CTRL_FULL,
}
hier = []
for name, ctrl in SETS.items():
    steps = {"M1": ctrl, "M2": ctrl+VARS_A, "M3": ctrl+VARS_A+VARS_B,
             "M4": ctrl+VARS_A+VARS_B+VARS_MOD}
    ms = {k: fit(v) for k, v in steps.items()}
    P(f"\n  [{name}]  파라미터 M4={len(steps['M4'])+1}")
    P(f"    {'모형':<4} {'PseudoR2':>10} {'AIC':>10} {'BIC':>10}   {'LR검정 vs 직전':>22}")
    prev = None
    for k, m in ms.items():
        lr = ""
        if prev is not None:
            stat = 2*(m.llf - prev.llf); dfree = m.df_model - prev.df_model
            lr = f"chi2={stat:7.3f} df={int(dfree):2d} p={stats.chi2.sf(stat, dfree):.4f}"
        P(f"    {k:<4} {mcf(m, y):>10.4f} {m.aic:>10.2f} {m.bic:>10.2f}   {lr:>22}")
        prev = m
    hier.append((name, ms))

M4_BASE, M4_EXP, M4_FULL = [h[1]["M4"] for h in hier]


# ============================================================
# §5 주효과 비교 — 세 모형 나란히
# ============================================================
P("\n" + "=" * 78); P("§5. M4 주효과 비교 (β / p)"); P("=" * 78)
P(f"  {'변수':<16} {'A.원논문':>18} {'B.+노출량':>18} {'C.+지역':>18}")
rows = []
for v in VARS_A + VARS_B + VARS_MOD + ["외국인비율", "log종사자수", "공사규모_1", "공사규모_3", "기성공정률_1", "기성공정률_2"]:
    cells = []
    for m in (M4_BASE, M4_EXP, M4_FULL):
        if v in m.params.index:
            b, p = m.params[v], m.pvalues[v]
            star = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "†" if p < .10 else ""
            cells.append(f"{b:+.3f} ({p:.3f}){star}")
        else:
            cells.append("-")
    P(f"  {v:<16} {cells[0]:>18} {cells[1]:>18} {cells[2]:>18}")
    rows.append([v] + cells)
pd.DataFrame(rows, columns=["변수", "A_원논문", "B_노출량", "C_지역"]).to_csv(
    OUT / "t1_main_effects_compare.csv", index=False, encoding="utf-8-sig")

P("\n  ★외국인비율 계수 변화 (생태학적 교란 점검)")
for nm, m in [("A 원논문", M4_BASE), ("B +노출량", M4_EXP), ("C +지역", M4_FULL)]:
    P(f"    {nm:<10} β={m.params['외국인비율']:+.4f}  p={m.pvalues['외국인비율']:.4f}")
chg = (M4_FULL.params["외국인비율"] - M4_BASE.params["외국인비율"]) / abs(M4_BASE.params["외국인비율"]) * 100
P(f"    → A 대비 C 에서 {chg:+.1f}% 변화")


# ============================================================
# §6 상호작용 — 개별 검정 + BH 보정
# ============================================================
P("\n" + "=" * 78); P("§6. 조절효과: M4 + 단일 상호작용항 개별 검정"); P("=" * 78)

def interactions(ctrl, tag):
    base = ctrl + VARS_A + VARS_B + VARS_MOD
    res = []
    for iv in VARS_A + VARS_B:
        for mo in VARS_MOD:
            nm = f"{iv}×{mo}"
            dd = D.copy()
            dd[nm] = z(dd[[iv]].astype(float))[iv] * z(dd[[mo]].astype(float))[mo]
            m = fit(base + [nm], data=dd)
            res.append((nm, m.params[nm], m.bse[nm], m.pvalues[nm], np.exp(m.params[nm])))
    r = pd.DataFrame(res, columns=["항", "beta", "se", "p", "OR"]).sort_values("p").reset_index(drop=True)
    k = len(r)
    r["BH_임계"] = (r.index + 1) / k * 0.05
    r["BH_유의"] = r["p"] <= r["BH_임계"]
    r["Bonf_p"] = (r["p"] * k).clip(upper=1)
    P(f"\n  [{tag}]  총 {k}개, EPV = {int(y.sum())}/{len(base)+2} = {y.sum()/(len(base)+2):.1f}")
    P(f"    {'상호작용항':<26} {'beta':>8} {'p':>8} {'OR':>7}  {'BH':>4} {'Bonf p':>8}")
    for _, x in r.head(8).iterrows():
        st = "***" if x.p < .001 else "**" if x.p < .01 else "*" if x.p < .05 else "†" if x.p < .10 else ""
        P(f"    {x['항']:<26} {x.beta:+8.4f} {x.p:8.4f}{st:<3} {x.OR:6.3f}  {'✓' if x.BH_유의 else '✗':>3} {x.Bonf_p:8.4f}")
    P(f"    p<0.05 {int((r.p<0.05).sum())}개 / p<0.10 {int((r.p<0.10).sum())}개 / BH통과 {int(r.BH_유의.sum())}개")
    P(f"    (완전 귀무 하 기대 위양성: p<0.05 → {k*0.05:.1f}개, p<0.10 → {k*0.10:.1f}개)")
    return r

r_base = interactions(CTRL_BASE, "A. 원논문 통제")
r_full = interactions(CTRL_FULL, "C. 노출량+지역 통제")
r_base.to_csv(OUT / "t2_interactions_base.csv", index=False, encoding="utf-8-sig")
r_full.to_csv(OUT / "t3_interactions_full.csv", index=False, encoding="utf-8-sig")


# ============================================================
# §7 전문지도 × 공사규모 (시행령 §59 법정 의무 경계)
# ============================================================
P("\n" + "=" * 78); P("§7. 전문지도 × 공사규모 (법정 의무 = 120억 미만)"); P("=" * 78)
P("  시행령 §59: 기술지도 의무 대상 = 1억 이상 ~ 120억 미만 → 소규모(50~120억)만 해당\n")

P(f"  {'구간':<26} {'n':>5} {'전문지도수혜':>12} {'수혜시사고':>10} {'미수혜시':>9} {'차이':>8}")
lab = {1: "소규모 50~120억 (의무)", 2: "중규모 120~800억", 3: "대규모 800억+"}
for k in (1, 2, 3):
    s = o[o.공사규모 == k]
    a = s[s.전문지도 == 1].accident.mean(); b = s[s.전문지도 == 0].accident.mean()
    P(f"  {lab[k]:<26} {len(s):>5} {s.전문지도.mean()*100:>11.1f}% {a*100:>9.1f}% {b*100:>8.1f}% {(a-b)*100:>+7.1f}%p")

dd = D.copy()
dd["전문지도×소규모"] = dd["전문지도"] * dd["공사규모_1"]
dd["전문지도×대규모"] = dd["전문지도"] * dd["공사규모_3"]
m = fit(CTRL_FULL + VARS_A + VARS_B + VARS_MOD + ["전문지도×소규모", "전문지도×대규모"], data=dd)
P("\n  회귀 검정 (기준: 중규모)")
for v in ["전문지도", "전문지도×소규모", "전문지도×대규모"]:
    P(f"    {v:<16} beta={m.params[v]:+.4f}  se={m.bse[v]:.4f}  p={m.pvalues[v]:.4f}  OR={np.exp(m.params[v]):.3f}")


# ============================================================
# §8 공사규모 층별 분석
# ============================================================
P("\n" + "=" * 78); P("§8. 공사규모 층별 분석"); P("=" * 78)
strat = []
for k in (1, 2, 3):
    sub = D[D.공사규모 == k].copy()
    yk = sub["accident"].astype(float)
    if yk.sum() < 30:
        P(f"\n  [{lab[k]}] 사고 {int(yk.sum())}건 — 표본 부족, 생략"); continue
    cols = [c for c in ["외국인비율", "log종사자수"] + [d for d in dum if not d.startswith("공사규모")]
            if sub[c].std() > 0] + VARS_A + VARS_B + VARS_MOD
    cols = [c for c in cols if sub[c].std() > 0]
    mk = fit(cols, data=sub)
    P(f"\n  [{lab[k]}]  n={len(sub)}  사고={int(yk.sum())}  EPV={yk.sum()/(len(cols)+1):.1f}")
    sig = [(v, mk.params[v], mk.pvalues[v]) for v in VARS_A+VARS_B+VARS_MOD if mk.pvalues[v] < 0.10]
    if sig:
        for v, b, p in sorted(sig, key=lambda x: x[2]):
            st = "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else "†"
            P(f"      {v:<16} beta={b:+.4f}  p={p:.4f}{st}")
    else:
        P("      p<0.10 변수 없음")
    strat.append((lab[k], len(sub), int(yk.sum())))

with open(OUT / "r01_report.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(log))
P(f"\n\n✓ 저장: {OUT}")
