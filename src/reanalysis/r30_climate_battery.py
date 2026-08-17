# -*- coding: utf-8 -*-
"""r30 — 미사용 문항 발굴 2: 안전문화 배터리 (Q16_1~18, 18문항)

r19가 Q13(위험지각 20문항)을 발굴했던 것과 같은 방식으로, 지금까지 18문항 중
3문항(Q16_10 교육훈련도움, Q16_14 정리정돈상태, Q16_17 작업중지권)만 모형에
투입되고 나머지 15문항은 29차 재분석 내내 완전히 미사용 상태였다.

건설업 조사표(230821판) 원문 확인 결과 문항 구성:
  경영진 태도(Q16_1~3): 강조/우선순위/중요시  ← 안전풍토 문헌의 고전적 "management
      commitment" 구성개념. 문서작업(Q14)과 달리 이건 태도이지 서류가 아니다.
  소통·참여(Q16_4~8): 회의 기회/터놓고 이야기/정기적 의견수렴/제안시스템/제안 대응
  교육 제공(Q16_9): 기회 제공 (도움 인식=10번은 이미 사용중)
  체계·자원(Q16_11~13): 규정절차 보유/규정절차 효과/시설장비보호구
  물리적 통제(Q16_15): 차량운행·통로 구분 ← 건설업 특유 문항(일반 조사표엔 없음).
      낙하·협착이 아니라 '깔림/충돌' 계열 사고의 공학적 통제 지표
  근로자 행동(Q16_16, 18): 절차준수/자발적 개선 (거부권=17번은 이미 사용중)

가설: 인증(서류형 준거)과 달리 이 배터리, 특히 경영진 태도(Q16_1~3)는
'준수(compliance)'가 아니라 '역량(capability)' 축을 직접 측정하는 후보다.
검정 순서: ①타당성(재해율과 음의 관계인가) ②인증과 무관하게 보호효과가
남는가(halo 아님을 보이는 것) ③기존 행동지수(4문항)를 능가하는가.
"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"; BASE = HERE.parent.parent
REPORT = OUT / "r30_report.txt"; log = []
def P(s=""):
    print(s, flush=True); log.append(str(s)); REPORT.write_text("\n".join(log), encoding="utf-8")

VA = ["안전조직수준", "위원회수준", "인증보유"]
VB = ["위험성평가수준", "교육훈련도움", "정리정돈상태", "작업중지권", "작업반장기여"]
VM = ["전문지도", "고용노동부감독", "안전보건공단지원"]
LIK4 = ["교육훈련도움", "정리정돈상태", "작업중지권", "작업반장기여"]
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

# ── Q16 배터리 전체 추출 ──
ITEMS = {f"Q16_{i}": None for i in range(1, 19)}
LAB = {
    1: "경영진_강조", 2: "경영진_우선순위", 3: "경영진_중요시",
    4: "회의기회", 5: "터놓고이야기", 6: "정기의견수렴", 7: "제안시스템", 8: "제안대응",
    9: "교육기회제공", 10: "교육훈련도움[기사용]",
    11: "규정절차보유", 12: "규정절차효과", 13: "시설장비보호구",
    14: "정리정돈상태[기사용]",
    15: "차량통로구분", 16: "절차준수행동",
    17: "작업중지권[기사용]", 18: "자발적개선",
}
Q16 = r[[f"Q16_{i}" for i in range(1, 19)]].apply(pd.to_numeric, errors="coerce")
Q16 = Q16.where((Q16 >= 1) & (Q16 <= 5))  # 9=무응답 제거
for i in range(1, 19):
    o[f"q16_{i}"] = Q16[f"Q16_{i}"].values

P("=" * 92); P("r30 — 안전문화 배터리(Q16_1~18) 미사용 15문항 발굴"); P("=" * 92)
P("\n[0] 문항별 기술통계 (기존 3문항 포함, ★=신규 사용)")
P(f"{'문항':<10}{'라벨':<16}{'평균':>6}{'SD':>6}{'상위2점(4~5)%':>14}{'인증군-비인증군 평균차':>22}")
for i in range(1, 19):
    col = f"q16_{i}"
    v = o[col]
    ceil = (v >= 4).mean() * 100
    diff = v[o["인증보유"] == 1].mean() - v[o["인증보유"] == 0].mean()
    star = "" if i in (10, 14, 17) else "★"
    P(f"{('Q16_'+str(i)):<10}{LAB[i]:<16}{v.mean():>6.2f}{v.std():>6.2f}{ceil:>13.1f}%{diff:>+22.3f}{star}")

# ── Cronbach's alpha 도우미 ──
def alpha(df):
    k = df.shape[1]
    return k / (k - 1) * (1 - df.var(ddof=1).sum() / df.sum(axis=1).var(ddof=1))

NEW15 = [f"q16_{i}" for i in [1,2,3,4,5,6,7,8,9,11,12,13,15,16,18]]
MGMT = [f"q16_{i}" for i in [1, 2, 3]]
COMM = [f"q16_{i}" for i in [4, 5, 6, 7, 8]]
SYS  = [f"q16_{i}" for i in [9, 11, 12, 13]]
PHYS = ["q16_15"]
WBEH = [f"q16_{i}" for i in [16, 18]]
FULL18 = [f"q16_{i}" for i in range(1, 19)]

P("\n[1] 신뢰도 (Cronbach's α, listwise)")
for nm, cols in [("전체18문항", FULL18), ("신규15문항", NEW15), ("경영진태도(1-3)", MGMT),
                  ("소통참여(4-8)", COMM), ("체계자원(9,11-13)", SYS), ("근로자행동(16,18)", WBEH)]:
    dd = o[cols].dropna()
    a = alpha(dd)
    P(f"  {nm:<20} α={a:.3f}   (n={len(dd)}, {len(cols)}문항)")

# ── 지수 구성 (z-표준화 평균) ──
def z(X): return (X - X.mean()) / X.std(ddof=0)

o["경영진태도"] = z(o[MGMT].astype(float)).mean(axis=1)
o["소통참여"] = z(o[COMM].astype(float)).mean(axis=1)
o["체계자원"] = z(o[SYS].astype(float)).mean(axis=1)
o["차량통로구분"] = o["q16_15"].astype(float)
o["근로자행동_신규"] = z(o[WBEH].astype(float)).mean(axis=1)

dum = {c: pd.get_dummies(o[c], prefix=c, dtype=int).drop(columns=[f"{c}_{b}"], errors="ignore")
       for c, b in BASEL.items()}
reg = pd.get_dummies(o["지역"], prefix="지역", dtype=int).drop(columns=["지역_1"], errors="ignore")
d = pd.concat([o] + list(dum.values()) + [reg], axis=1); d = d.loc[:, ~d.columns.duplicated()]
SITE = sum([list(v.columns) for v in dum.values()], []) + list(reg.columns) + ["외국인비율"]

def nb_one(cols, target, sub=None):
    dd = d if sub is None else d.loc[sub]
    cols = list(dict.fromkeys(cols))
    dd = dd.dropna(subset=cols)
    X = sm.add_constant(z(dd[cols].astype(float)), has_constant="add")
    m = sm.GLM(dd["사고건수"], X, family=sm.families.NegativeBinomial(alpha=1.0),
               offset=np.log(dd["종사자수"].values), var_weights=dd["WT2"].values).fit(scale="X2")
    b, se, p = m.params[target], m.bse[target], m.pvalues[target]
    return np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), p, len(dd)

def show(t, nm):
    irr, lo, hi, p, n = t
    st = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "†" if p < .10 else ""
    P(f"    {nm:<38} IRR {irr:.3f} [{lo:.3f}, {hi:.3f}]  p={p:.4f}{st}  (n={n})")

NEWCOLS = ["경영진태도", "소통참여", "체계자원", "차량통로구분", "근로자행동_신규"]

P("\n" + "=" * 92); P("[2] 타당성 — 신규 지수 단독 (음의 방향이어야 정상)"); P("=" * 92)
for c in NEWCOLS:
    show(nb_one([c], c), c + " 단독")
P()
for c in NEWCOLS:
    show(nb_one([c] + SITE, c), c + " + 현장특성")

P("\n" + "=" * 92); P("[3] ★인증 효과, 각 신규 지수 보정 후에도 생존하는가"); P("=" * 92)
show(nb_one(["인증보유"] + SITE, "인증보유"), "기존 (지수 없이)")
for c in NEWCOLS:
    show(nb_one(["인증보유", c] + SITE, "인증보유"), f"인증보유 (+{c} 보정)")
    show(nb_one(["인증보유", c] + SITE, c), f"  └ 같은 모형의 {c}")

P("\n" + "=" * 92); P("[4] ★★경영진태도 — 완전모형(기존 8개 안전변수+조절3) 대비"); P("=" * 92)
FULL_EXIST = VA + VB + VM
show(nb_one(FULL_EXIST + SITE, "인증보유"), "기존 완전모형의 인증보유")
show(nb_one(FULL_EXIST + ["경영진태도"] + SITE, "인증보유"), "+경영진태도 투입 후 인증보유")
show(nb_one(FULL_EXIST + ["경영진태도"] + SITE, "경영진태도"), "  └ 같은 모형의 경영진태도")
show(nb_one(FULL_EXIST + ["경영진태도", "소통참여", "체계자원", "차량통로구분", "근로자행동_신규"] + SITE,
            "경영진태도"), "5개 신규지수 동시투입 - 경영진태도")
show(nb_one(FULL_EXIST + ["경영진태도", "소통참여", "체계자원", "차량통로구분", "근로자행동_신규"] + SITE,
            "인증보유"), "  └ 같은 모형의 인증보유")

P("\n" + "=" * 92); P("[5] 기존 행동지수(4문항)와 신규지수의 관계 — 겹치는 구성개념인가"); P("=" * 92)
d["행동지수_기존"] = z(d[LIK4].astype(float)).mean(axis=1)
for c in NEWCOLS:
    corr = d[["행동지수_기존", c]].dropna().corr().iloc[0, 1]
    P(f"    행동지수(기존4문항) vs {c:<14} r={corr:+.3f}")
show(nb_one(["행동지수_기존"] + SITE, "행동지수_기존"), "행동지수(기존) 단독+현장특성")
show(nb_one(["행동지수_기존", "경영진태도"] + SITE, "행동지수_기존"), "  같은 모형 행동지수(경영진태도 보정)")
show(nb_one(["행동지수_기존", "경영진태도"] + SITE, "경영진태도"), "  같은 모형 경영진태도(행동지수 보정)")

P("\n" + "=" * 92); P("[6] 인증-경영진태도 상관 (halo 점검: 인증이 실제 경영진 태도와 얼마나 겹치나)"); P("=" * 92)
for c in NEWCOLS:
    corr = d[["인증보유", c]].dropna().corr().iloc[0, 1]
    P(f"    인증보유 vs {c:<14} r={corr:+.3f}")
P("    (참고: r24 음성대조 위원회vs인증 SMD상관 r=0.896 이었음. 이보다 낮으면 halo 아님을 지지)")

P("\n[7] 차량통로구분(Q16_15) 단독 — 건설업 특유 공학적통제 문항, 원시 대조")
lo_v = o.loc[o["차량통로구분"] <= 2, "사고건수"].sum(), o.loc[o["차량통로구분"] <= 2, "종사자수"].sum()
hi_v = o.loc[o["차량통로구분"] >= 4, "사고건수"].sum(), o.loc[o["차량통로구분"] >= 4, "종사자수"].sum()
P(f"    구분안됨(1-2점, n={int((o['차량통로구분']<=2).sum())}): 사고 {lo_v[0]:.0f}건/종사자 {lo_v[1]:.0f}명"
  f" = {lo_v[0]/lo_v[1]*100:.3f}건/100인")
P(f"    잘구분(4-5점, n={int((o['차량통로구분']>=4).sum())}): 사고 {hi_v[0]:.0f}건/종사자 {hi_v[1]:.0f}명"
  f" = {hi_v[0]/hi_v[1]*100:.3f}건/100인")

P("\n✓ 저장: " + str(REPORT))
