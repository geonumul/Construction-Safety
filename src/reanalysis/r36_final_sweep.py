# -*- coding: utf-8 -*-
"""r36 — 최종 소탕: 나머지 저순위 컬럼 + ★이전 라벨링 오류 정정

★정정 사항: 대화 중 "Q19-22 빠른 검증"이라며 콘솔에서 돌렸던 임시 점검이
컬럼번호를 하나씩 밀려 잘못 잡았었다. 실제 매핑은:
  Q18_1=교육훈련실시(2020) / Q19_1=일반건강진단실시(2020) /
  Q20_1=특수건강진단실시(2020) / Q21_1=작업환경측정실시(2020) / Q22=원청·하도급 구분
당시 "작업환경측정(Q22) IRR 1.222 p=.014"라고 보고했던 건 사실 Q22(원청=1 vs
하도급=2, 자체공사·기타 제외)를 잘못 그렇게 부른 것이었다. 이 스크립트에서
①정확한 라벨로 Q18_1/Q19_1/Q20_1/Q21_1 재검증 ②Q22를 통제변수까지 넣어 제대로
재검증 ③나머지 잔여 저순위 컬럼(부서장직급, 사후관리조치이행, 법 인지도의
'도움될지' 하위문항, 희망서비스) 소탕 ④질병건수 최종 확인.
"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"; BASE = HERE.parent.parent
REPORT = OUT / "r36_report.txt"; log = []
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

def num(c): return pd.to_numeric(r[c], errors="coerce")

dum = {c: pd.get_dummies(o[c], prefix=c, dtype=int).drop(columns=[f"{c}_{b}"], errors="ignore")
       for c, b in BASEL.items()}
reg = pd.get_dummies(o["지역"], prefix="지역", dtype=int).drop(columns=["지역_1"], errors="ignore")
d = pd.concat([o] + list(dum.values()) + [reg], axis=1); d = d.loc[:, ~d.columns.duplicated()]
SITE = sum([list(v.columns) for v in dum.values()], []) + list(reg.columns) + ["외국인비율"]

def z(X): return (X - X.mean()) / X.std(ddof=0)

def nb_one(cols, target):
    dd = d.dropna(subset=cols)
    keep = [c for c in cols if c == target or dd[c].astype(float).std(ddof=0) > 0]
    X = sm.add_constant(z(dd[keep].astype(float)), has_constant="add")
    m = sm.GLM(dd["사고건수"], X, family=sm.families.NegativeBinomial(alpha=1.0),
               offset=np.log(dd["종사자수"].values), var_weights=dd["WT2"].values).fit(scale="X2")
    b, se, p = m.params[target], m.bse[target], m.pvalues[target]
    return np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), p, len(dd)

def show(t, nm):
    irr, lo, hi, p, n = t
    st = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "†" if p < .10 else ""
    P(f"    {nm:<34} IRR {irr:.3f} [{lo:.3f}, {hi:.3f}]  p={p:.4f}{st}  (n={n})")

P("=" * 92); P("r36 — 최종 소탕 + 이전 라벨링 오류 정정"); P("=" * 92)

P("\n[0] ★정정: 올바른 매핑으로 2020년 이행지표 재검증 (현장특성 보정)")
for c, nm in [("Q18_1", "교육훈련실시_2020(진짜)"), ("Q19_1", "일반건강진단실시_2020(진짜)"),
              ("Q20_1", "특수건강진단실시_2020(진짜)"), ("Q21_1", "작업환경측정실시_2020(진짜)")]:
    v = num(c)
    o[nm] = (v.where(v.isin([1, 2])) == 1).astype(float)
    o.loc[~v.isin([1, 2]), nm] = np.nan
    d[nm] = o[nm].values
    show(nb_one([nm] + SITE, nm), nm)

P("\n[1] ★정정: Q22(원청/하도급/자체공사/기타) — 제대로 4범주 더미로 재검증")
q22 = num("Q22")
o["Q22_원청"] = (q22 == 1).astype(float); o.loc[q22.isna(), "Q22_원청"] = np.nan
o["Q22_하도급"] = (q22 == 2).astype(float); o.loc[q22.isna(), "Q22_하도급"] = np.nan
o["Q22_자체공사"] = (q22 == 3).astype(float); o.loc[q22.isna(), "Q22_자체공사"] = np.nan
d["Q22_하도급"] = o["Q22_하도급"].values
d["Q22_자체공사"] = o["Q22_자체공사"].values
P(f"    분포: 원청 {int((q22==1).sum())} / 하도급 {int((q22==2).sum())} / 자체공사 {int((q22==3).sum())} / 기타 {int((q22==4).sum())}")
show(nb_one(["Q22_하도급"] + SITE, "Q22_하도급"), "하도급(원청 대비) + 현장특성")
show(nb_one(["Q22_하도급", "인증보유"] + SITE, "Q22_하도급"), "  └ 인증 보정 후")
show(nb_one(["Q22_자체공사"] + SITE, "Q22_자체공사"), "자체공사(원청 대비) + 현장특성")

P("\n[2] 사후관리조치 이행노력 (건강진단·작환측정 결과 대응, 조건부라 표본 작음)")
for c, nm in [("Q19_3", "일반건강진단_사후조치이행"), ("Q20_3", "특수건강진단_사후조치이행"),
              ("Q21_2", "작업환경측정_노출저감노력")]:
    v = num(c).where(lambda x: x.isin([1, 2, 3, 4]))
    o[nm] = v.values; d[nm] = v.values
    show(nb_one([nm] + SITE, nm), nm)

P("\n[3] 부서장 직급 (Q6_2, 1=임원~4=기타, 조건부표본)")
q62 = num("Q6_2").where(lambda x: x.isin([1, 2, 3, 4]))
o["부서장직급"] = q62.values; d["부서장직급"] = q62.values
show(nb_one(["부서장직급"] + SITE, "부서장직급"), "부서장직급(낮을수록 고위직)")

P("\n[4] 개정법·중처법이 '도움될 것'이라는 인식 (Q32_1/Q33_1)")
for c, nm in [("Q32_1", "개정법_도움인식"), ("Q33_1", "중처법_도움인식")]:
    v = num(c).where(lambda x: x.isin([1, 2, 3, 4]))
    o[nm] = v.values; d[nm] = v.values
    show(nb_one([nm] + SITE, nm), nm)

P("\n[5] 희망 외부서비스 1순위 = 교육훈련(Q29_1==1, 45.4%가 선택 - 최다)")
q29 = num("Q29_1")
o["희망_교육훈련"] = (q29 == 1).astype(float); d["희망_교육훈련"] = o["희망_교육훈련"].values
show(nb_one(["희망_교육훈련"] + SITE, "희망_교육훈련"), "1순위=교육훈련 희망")

P("\n[6] 질병 건수(Q27_2 2020 / Q27_4 2021) — 최종 확인")
for c in ["Q27_2_1", "Q27_2_2", "Q27_2_3", "Q27_4_1", "Q27_4_2", "Q27_4_3"]:
    v = num(c).replace(999, np.nan)
    P(f"    {c}: 합계 {v.sum():.0f}건, 1건이상 사업장 {int((v>0).sum())}개")
P("    → 표본 전체 1,372곳 중 최대 23곳만 1건 이상. 모형 적합 불가 수준. 확인만 하고 미사용 확정.")

P("\n✓ 저장: " + str(REPORT))
