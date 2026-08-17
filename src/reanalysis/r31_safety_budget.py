# -*- coding: utf-8 -*-
"""r31 — 미사용 변수 발굴 3: 산업안전보건관리비 (Q25/Q26, 금액 변수)

r19(위험지각)·r30(안전문화)이 발굴한 건 전부 리커트 자기보고(1~5)였다.
Q25/Q26은 성격이 다르다 — **원화 금액**이다. 건설업 현장은 법정 의무로
'산업안전보건관리비'를 계상·집행해야 하고(산업안전보건법 시행규칙), 설문은
이를 실제 사용액 총계(Q26T)와 8개 세부 항목 비율(Q26_1_1~8: 안전관리자 인건비,
안전시설비, 개인보호구, 안전진단비, 교육비, 근로자건강관리비, 기술지도비,
★본사 사용비)로 나눠 묻는다.

'본사 사용비' 비율은 특히 흥미롭다 — 현장이 아니라 본사로 전용되는 비중이라,
안전예산이 실제로 현장에 쓰이는지 서류상 계상만 되고 이탈하는지를 가르는
지표다. 자기보고 태도 변수가 전혀 잡지 못하는 '실제 자원배분'을 직접 잰다.

한계: Q26T 응답률 67.7%(1017/1502), 세부비율 33.2%(498/1502)로 다른 변수보다
낮다 — 완전사례 표본이 크게 준다. 탐색적 결과로 다룰 것.
"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"; BASE = HERE.parent.parent
REPORT = OUT / "r31_report.txt"; log = []
def P(s=""):
    print(s, flush=True); log.append(str(s)); REPORT.write_text("\n".join(log), encoding="utf-8")

BASEL = {"공사규모": 2, "발주처": 2, "기성공정률": 3, "공사종류": 7}

raw = pd.read_csv(BASE / "data" / "raw_2021.csv", encoding="cp949", low_memory=False)
o = pd.read_csv(OUT / "reanalysis_data.csv", encoding="utf-8-sig")
r = raw.loc[~(raw.Q27_3_1.isna() & raw.Q27_3_2.isna() & raw.Q27_3_3.isna())]
r = r.loc[r.Q27_3_3 != 30]; r = r.loc[r.Q6 != 9]
r = r.loc[~(r.Q10.isin([4, 9]) | (r.Q10_1 == 9))]
r = r.loc[r.Q14.notna()]; r = r.loc[r.Q9 != 9]
r = r.loc[~(r[["Q4_1", "Q4_2", "Q4_3", "Q4_4"]] == 99999).any(axis=1)].reset_index(drop=True)
o = o.copy()
o["사고건수"] = (r.Q27_3_1.fillna(0) + r.Q27_3_2.fillna(0) + r.Q27_3_3.fillna(0)).values
o["WT2"] = pd.to_numeric(r.WT2, errors="coerce").values

# ── Q25/Q26 추출 ──
q26T = pd.to_numeric(r.Q26T, errors="coerce").replace(9999999, np.nan)
q25 = pd.to_numeric(r.Q25, errors="coerce").replace([9999998, 9999999], np.nan)
o["관리비총액_만원"] = q26T.values
o["관리비계상액_만원"] = q25.values
LAB8 = ["안전관리자인건비", "안전시설비", "개인보호구", "안전진단비",
        "안전보건교육비", "근로자건강관리비", "기술지도비", "본사사용비"]
for i, nm in enumerate(LAB8, start=1):
    v = pd.to_numeric(r[f"Q26_1_{i}"], errors="coerce")
    o[f"비율_{nm}"] = v.where(v != 999).values

o["관리비_1인당"] = o["관리비총액_만원"] / o["종사자수"]
o["log관리비_1인당"] = np.log1p(o["관리비_1인당"])
o["log관리비계상액"] = np.log1p(o["관리비계상액_만원"])

P("=" * 92); P("r31 — 산업안전보건관리비 (Q25/Q26, 금액 기반 변수) 발굴"); P("=" * 92)
P(f"\n[0] 응답률")
P(f"    계상액(Q25)       {o['관리비계상액_만원'].notna().sum()}/{len(o)}  ({o['관리비계상액_만원'].notna().mean()*100:.1f}%)")
P(f"    사용총액(Q26T)     {o['관리비총액_만원'].notna().sum()}/{len(o)}  ({o['관리비총액_만원'].notna().mean()*100:.1f}%)")
for nm in LAB8:
    v = o[f"비율_{nm}"]
    P(f"    비율_{nm:<12} n={v.notna().sum():<5} 평균 {v.mean():.2f}%  중앙값 {v.median():.1f}%  0%비율 {(v==0).mean()*100:.1f}%")

dum = {c: pd.get_dummies(o[c], prefix=c, dtype=int).drop(columns=[f"{c}_{b}"], errors="ignore")
       for c, b in BASEL.items()}
reg = pd.get_dummies(o["지역"], prefix="지역", dtype=int).drop(columns=["지역_1"], errors="ignore")
d = pd.concat([o] + list(dum.values()) + [reg], axis=1); d = d.loc[:, ~d.columns.duplicated()]
SITE = sum([list(v.columns) for v in dum.values()], []) + list(reg.columns) + ["외국인비율"]

def z(X): return (X - X.mean()) / X.std(ddof=0)

def nb_one(cols, target, sub=None):
    dd = d if sub is None else d.loc[sub]
    cols = list(dict.fromkeys(cols))
    dd = dd.dropna(subset=cols)
    keep = [c for c in cols if c == target or dd[c].astype(float).std(ddof=0) > 0]
    cols = keep
    X = sm.add_constant(z(dd[cols].astype(float)), has_constant="add")
    m = sm.GLM(dd["사고건수"], X, family=sm.families.NegativeBinomial(alpha=1.0),
               offset=np.log(dd["종사자수"].values), var_weights=dd["WT2"].values).fit(scale="X2")
    b, se, p = m.params[target], m.bse[target], m.pvalues[target]
    return np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), p, len(dd)

def show(t, nm):
    irr, lo, hi, p, n = t
    st = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "†" if p < .10 else ""
    P(f"    {nm:<42} IRR {irr:.3f} [{lo:.3f}, {hi:.3f}]  p={p:.4f}{st}  (n={n})")

P("\n" + "=" * 92); P("[1] 안전관리비 투입강도(1인당, log) → 재해율"); P("=" * 92)
show(nb_one(["log관리비_1인당"], "log관리비_1인당"), "1인당 관리비 단독")
show(nb_one(["log관리비_1인당"] + SITE, "log관리비_1인당"), "1인당 관리비 + 현장특성")
show(nb_one(["log관리비_1인당", "인증보유"] + SITE, "log관리비_1인당"), "  └ 인증 보정 후 관리비")
show(nb_one(["log관리비_1인당", "인증보유"] + SITE, "인증보유"), "  └ 관리비 보정 후 인증")

P("\n" + "=" * 92); P("[2] ★본사사용비 비율(전용 지표) → 재해율 (양의 방향이면 '전용=위험' 가설 지지)"); P("=" * 92)
show(nb_one(["비율_본사사용비"], "비율_본사사용비"), "본사사용비% 단독")
show(nb_one(["비율_본사사용비"] + SITE, "비율_본사사용비"), "본사사용비% + 현장특성")
show(nb_one(["비율_본사사용비", "log관리비_1인당"] + SITE, "비율_본사사용비"), "  └ 총투입강도 보정 후")

P("\n[3] 세부 8항목 비율 → 재해율 (개별, 현장특성 보정)")
for nm in LAB8:
    show(nb_one([f"비율_{nm}"] + SITE, f"비율_{nm}"), f"비율_{nm}")

P("\n" + "=" * 92); P("[4] 인증보유·경영진태도와 관리비 배분의 관계 (실제 돈이 태도를 따라가는가)"); P("=" * 92)
if "경영진태도" not in d.columns:
    MGMT = [f"Q16_{i}" for i in [1, 2, 3]]
    mg = r[MGMT].apply(pd.to_numeric, errors="coerce")
    mg = mg.where((mg >= 1) & (mg <= 5))
    d["경영진태도"] = z(mg.astype(float)).mean(axis=1).values
for c in ["log관리비_1인당", "비율_본사사용비", "비율_안전시설비", "비율_개인보호구"]:
    sub = d[["인증보유", "경영진태도", c]].dropna()
    r1 = sub[["인증보유", c]].corr().iloc[0, 1]
    r2 = sub[["경영진태도", c]].corr().iloc[0, 1]
    P(f"    {c:<16} vs 인증보유 r={r1:+.3f}   vs 경영진태도 r={r2:+.3f}  (n={len(sub)})")

P("\n✓ 저장: " + str(REPORT))
