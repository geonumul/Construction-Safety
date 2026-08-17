# -*- coding: utf-8 -*-
"""r25 — 투고 전 마지막 보수
[A] 홀드아웃 강화: 제조·서비스에 확장 통제(서류작업·감독자평가·교육평가·관리감독자수) 추가
[B] 실사보고서에서 응답률·완료율 추출
[C] 최종보고서 표지에서 공식 영문 조사명 추출
[D] 주 모형 최종 사양 잠금 + 출판용 계수표 생성
"""
import sys, io, warnings, re
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
import fitz

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"; BASE = HERE.parent.parent
DL = Path(r"C:\Users\8268g\Downloads\[CSV] 제10차 산업안전보건_실태조사_제공용(230824) (1)")
RPT = Path(r"d:\14. Dev Project\Safety Science\03_통계법령\실태조사_보고서")
REPORT = OUT / "r25_report.txt"; log = []
def P(s=""):
    print(s, flush=True); log.append(str(s)); REPORT.write_text("\n".join(log), encoding="utf-8")
def rd(p):
    for enc in ("cp949", "utf-8-sig"):
        try: return pd.read_csv(p, encoding=enc, low_memory=False)
        except Exception: continue
def num(s): return pd.to_numeric(s, errors="coerce")
def z(X): return (X - X.mean()) / X.std(ddof=0)

# ═══ [A] 홀드아웃 강화 ═══
P("=" * 92); P("[A] 홀드아웃 강화 — 확장 통제에서도 서는가 (약점 직접 보수)"); P("=" * 92)
frames = []
for fn, ind in [("제10차 산업안전보건 실태조사_raw data_제조업_230824.csv", "제조"),
                ("제10차 산업안전보건 실태조사_raw data_서비스업_230824.csv", "서비스")]:
    t = rd(DL / fn); t["_ind"] = ind; frames.append(t)
mfall = pd.concat(frames, ignore_index=True)
m2 = pd.DataFrame()
m2["y21"] = num(mfall.Q27_3_1).fillna(0) + num(mfall.Q27_3_2).fillna(0) + num(mfall.Q27_3_3).fillna(0)
allnan = mfall[["Q27_3_1","Q27_3_2","Q27_3_3"]].apply(num).isna().all(axis=1)
m2["N"] = num(mfall.Q1_1).replace([99999, 999], np.nan)
m2["cert"] = ((num(mfall.Q13_1) == 1) | (num(mfall.Q13_2) == 1)).astype(int)
q14 = [c for c in mfall.columns if c.startswith("Q14_") and c.count("_") == 1]
H = mfall[q14].apply(num).replace(999, np.nan); m2["hz"] = H.where((H>=1)&(H<=5)).mean(axis=1)
m2["WT"] = num(mfall.WT2); m2["SQ3"] = num(mfall.SQ3); m2["SQ5"] = num(mfall.get("SQ5", 1))
m2["_ind"] = mfall._ind.values
# 확장 통제 후보
m2["pw"] = num(mfall.Q15)                                   # 문서작업 1/2/3
m2["감독자평가"] = num(mfall.get("Q18_4")).where(lambda s: s.between(1, 5))
m2["교육평가"] = num(mfall.get("Q17_10")).where(lambda s: s.between(1, 5))
m2["관리감독자수"] = np.log1p(num(mfall.get("Q12")).replace(999, np.nan))
m2["외국인비율"] = (num(mfall.Q1_3).replace([99999, 999], np.nan) / m2.N * 100)
ok = (~allnan) & m2.N.notna() & (m2.N > 0) & (m2.y21 <= m2.N) & m2.WT.notna()
m2 = m2.loc[ok].reset_index(drop=True)
sz = pd.get_dummies(m2.SQ3, prefix="sz", dtype=int).iloc[:, 1:]
rg = pd.get_dummies(m2.SQ5, prefix="rg", dtype=int).iloc[:, 1:]
ind_d = pd.get_dummies(m2._ind, prefix="ind", dtype=int).iloc[:, 1:]
dM = pd.concat([m2, sz, rg, ind_d], axis=1)
BASEC = list(sz.columns) + list(rg.columns) + list(ind_d.columns) + ["hz"]

def nbfit(df, cols, target):
    cols = [c for c in dict.fromkeys(cols) if df[c].astype(float).std() > 0]
    df = df.dropna(subset=cols)
    cols = [c for c in cols if df[c].astype(float).std() > 0]   # dropna 후 상수화 재점검
    X = sm.add_constant(z(df[cols].astype(float)), has_constant="add")
    m = sm.GLM(df.y21, X, family=sm.families.NegativeBinomial(alpha=1.0),
               offset=np.log(df.N.values), var_weights=df.WT.values).fit(scale="X2")
    b, se, p = m.params[target], m.bse[target], m.pvalues[target]
    return b, se, p, len(df)
def line(t, nm):
    b, se, p, n = t
    st = "***" if p<.001 else "**" if p<.01 else "*" if p<.05 else "†" if p<.10 else ""
    P(f"    {nm:<46} IRR {np.exp(b):.3f} [{np.exp(b-1.96*se):.3f}, {np.exp(b+1.96*se):.3f}]  p={p:.4f}{st}  n={n}")

line(nbfit(dM, ["cert"] + BASEC, "cert"), "① 기본 (규모·지역·산업·위험인식)")
dM["pw_d2"] = (dM.pw == 2).astype(int); dM["pw_d1"] = (dM.pw == 1).astype(int)
line(nbfit(dM, ["cert", "pw_d1", "pw_d2"] + BASEC, "cert"), "② + 문서작업")
line(nbfit(dM, ["cert", "pw_d1", "pw_d2", "감독자평가", "교육평가"] + BASEC, "cert"), "③ + 감독자·교육 평가")
line(nbfit(dM, ["cert", "pw_d1", "pw_d2", "감독자평가", "교육평가", "관리감독자수", "외국인비율"] + BASEC, "cert"),
     "④ + 관리감독자수·외국인비율 (최대 확장)")
P("\n  → ①~④ 전 구간에서 방향·크기 유지되면 '얇은 통제' 공격 봉쇄")

# ═══ [B] 응답률 ═══
P("\n" + "=" * 92); P("[B] 실사보고서 — 응답률·컨택 결과"); P("=" * 92)
doc = fitz.open(RPT / "2021년 제10차 산업안전보건 실태조사_실사보고서.pdf")
for pn in range(43, 56):
    t = re.sub(r"[ \t]+", " ", doc[pn-1].get_text()).replace("\n", " ")
    if any(k in t for k in ["컨택 결과", "완료율", "응답률", "성공률", "회수 현황", "대체"]):
        P(f"\n  --- p.{pn} ---"); P("  " + t[:1000])
doc.close()

# ═══ [C] 공식 영문 조사명 ═══
P("\n" + "=" * 92); P("[C] 최종보고서 표지 — 공식 영문명"); P("=" * 92)
doc = fitz.open(RPT / "2021년 제10차 산업안전보건 실태조사_최종보고서.pdf")
for pn in range(1, 6):
    t = doc[pn-1].get_text()
    eng = re.findall(r"[A-Za-z][A-Za-z ,&\-:0-9]{15,90}", t)
    if eng:
        P(f"  p.{pn}: " + " | ".join(e.strip() for e in eng[:6]))
doc.close()

# ═══ [D] 주 모형 잠금 + 출판 계수표 ═══
P("\n" + "=" * 92); P("[D] 주 모형(PRIMARY) 최종 잠금 — 출판용 계수표 생성"); P("=" * 92)
raw = rd(BASE / "data" / "raw_2021.csv")
o = pd.read_csv(OUT / "reanalysis_data.csv", encoding="utf-8-sig")
r = raw.loc[~(num(raw.Q27_3_1).isna() & num(raw.Q27_3_2).isna() & num(raw.Q27_3_3).isna())]
r = r.loc[num(r.Q27_3_3) != 30]; r = r.loc[num(r.Q6) != 9]
r = r.loc[~(num(r.Q10).isin([4, 9]) | (num(r.Q10_1) == 9))]
r = r.loc[r.Q14.notna()]; r = r.loc[num(r.Q9) != 9]
r = r.loc[~(r[["Q4_1","Q4_2","Q4_3","Q4_4"]].apply(num) == 99999).any(axis=1)].reset_index(drop=True)
o = o.copy()
o["y21"] = (num(r.Q27_3_1).fillna(0) + num(r.Q27_3_2).fillna(0) + num(r.Q27_3_3).fillna(0)).values
o["WT"] = num(r.WT2).values
q13 = [c for c in r.columns if c.startswith("Q13_")]
Hc = r[q13].apply(num).replace(999, np.nan); o["hz"] = Hc.where((Hc>=1)&(Hc<=5)).mean(axis=1).values
BASEL = {"공사규모": 2, "발주처": 2, "기성공정률": 3, "공사종류": 7}
parts = [pd.get_dummies(o[c], prefix=c, dtype=int).drop(columns=[f"{c}_{b}"], errors="ignore") for c, b in BASEL.items()]
parts.append(pd.get_dummies(o["지역"], prefix="지역", dtype=int).drop(columns=["지역_1"], errors="ignore"))
Cc = pd.concat(parts, axis=1); Cc = Cc.loc[:, ~Cc.columns.duplicated()]
dC = pd.concat([o, Cc], axis=1); dC = dC.loc[:, ~dC.columns.duplicated()]
VA = ["안전조직수준","위원회수준","인증보유"]; VB = ["위험성평가수준","교육훈련도움","정리정돈상태","작업중지권","작업반장기여"]
VM = ["전문지도","고용노동부감독","안전보건공단지원"]
PRIMARY = VA + VB + VM + ["외국인비율", "hz"] + list(Cc.columns)
X = sm.add_constant(z(dC[PRIMARY].astype(float)), has_constant="add")
m = sm.GLM(o.y21, X, family=sm.families.NegativeBinomial(alpha=1.0),
           offset=np.log(o.종사자수.values), var_weights=o.WT.values).fit(scale="X2")
rows = []
for v in PRIMARY:
    b, se, p = m.params[v], m.bse[v], m.pvalues[v]
    rows.append({"variable": v, "IRR": round(np.exp(b), 3),
                 "CI_low": round(np.exp(b-1.96*se), 3), "CI_high": round(np.exp(b+1.96*se), 3),
                 "p": round(p, 4)})
T2 = pd.DataFrame(rows)
T2.to_csv(OUT / "PUB_T2_primary_model.csv", index=False, encoding="utf-8-sig")
P(f"  PRIMARY 모형: 가중 음이항 + log(종사자수) offset, n={len(o)}, 파라미터 {X.shape[1]}")
P(f"  핵심 계수:")
for v in ["인증보유", "위험성평가수준", "정리정돈상태", "hz"]:
    x = T2[T2.variable == v].iloc[0]
    P(f"    {v:<12} IRR {x.IRR} [{x.CI_low}, {x.CI_high}]  p={x.p}")
P(f"  → 출판용 전체 계수표 저장: PUB_T2_primary_model.csv ({len(T2)}행)")
P("\n✓ 저장: " + str(REPORT))
