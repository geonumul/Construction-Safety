# -*- coding: utf-8 -*-
"""r12 — 인증 효과의 (1) 사양 곡선 40종 (2) 무작위화 추론 (3) 통제블록 제외 민감도"""
import sys, io, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = Path(__file__).resolve().parent; OUT = HERE / "outputs"; BASE = HERE.parent.parent
REPORT = OUT / "r12_report.txt"; log = []
def P(s=""):
    print(s, flush=True); log.append(str(s)); REPORT.write_text("\n".join(log), encoding="utf-8")

VA = ["안전조직수준", "위원회수준", "인증보유"]
VB = ["위험성평가수준", "교육훈련도움", "정리정돈상태", "작업중지권", "작업반장기여"]
VM = ["전문지도", "고용노동부감독", "안전보건공단지원"]
BASEL = {"공사규모": 2, "발주처": 2, "기성공정률": 3, "공사종류": 7}
SEED = 42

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

dum = {}
for c, b in BASEL.items():
    dum[c] = pd.get_dummies(o[c], prefix=c, dtype=int).drop(columns=[f"{c}_{b}"], errors="ignore")
reg = pd.get_dummies(o["지역"], prefix="지역", dtype=int).drop(columns=["지역_1"], errors="ignore")
d = pd.concat([o] + list(dum.values()) + [reg], axis=1); d = d.loc[:, ~d.columns.duplicated()]
def z(X): return (X - X.mean()) / X.std(ddof=0)
N = o.종사자수.values.astype(float)
mid = o.기성공정률.map({1: .05, 2: .20, 3: .40, 4: .60, 5: .80, 6: .95}).values
Ycnt = o.사고건수; Ybin = o.accident.astype(float)
W1 = np.ones(len(o)); W2 = o.WT2.values

FULLC = ["외국인비율"] + sum([list(v.columns) for v in dum.values()], []) + \
        [x for x in VA if x != "인증보유"] + VB + VM
MINC = list(dum["공사규모"].columns) + list(dum["기성공정률"].columns)

# ── (1) 사양 곡선 ──
P("=" * 86); P("r12 — [1] 사양 곡선: 합리적 분석 조합 전부에서 인증 효과"); P("=" * 86)
rows = []
for fam_nm, fam in [("NB", sm.families.NegativeBinomial(alpha=1.0)), ("Poisson", sm.families.Poisson())]:
    for w_nm, w in [("무가중", W1), ("WT2", W2)]:
        for rg_nm, rg_cols in [("지역X", []), ("지역O", list(reg.columns))]:
            for off_nm, off, drop_prog in [("logN", np.log(N), False),
                                           ("person-time", np.log(N * mid), True)]:
                for ct_nm, ct in [("완전통제", FULLC), ("최소통제", MINC)]:
                    cols = [c for c in ct + rg_cols if not (drop_prog and c.startswith("기성공정률"))]
                    cols = list(dict.fromkeys(cols)) + ["인증보유"]
                    X = sm.add_constant(z(d[cols].astype(float)), has_constant="add")
                    try:
                        m = sm.GLM(Ycnt, X, family=fam, offset=off, var_weights=w).fit(scale="X2")
                        rows.append((f"count-{fam_nm}", w_nm, rg_nm, off_nm, ct_nm,
                                     np.exp(m.params["인증보유"]), m.pvalues["인증보유"]))
                    except Exception:
                        pass
# 이진 로짓 (logN을 공변량으로)
for w_nm, w in [("무가중", W1), ("WT2", W2)]:
    for rg_nm, rg_cols in [("지역X", []), ("지역O", list(reg.columns))]:
        for ct_nm, ct in [("완전통제", FULLC), ("최소통제", MINC)]:
            cols = list(dict.fromkeys(ct + rg_cols)) + ["log종사자수", "인증보유"]
            X = sm.add_constant(z(d[cols].astype(float)), has_constant="add")
            try:
                m = sm.GLM(Ybin, X, family=sm.families.Binomial(), var_weights=w).fit()
                rows.append(("binary-logit", w_nm, rg_nm, "logN공변량", ct_nm,
                             np.exp(m.params["인증보유"]), m.pvalues["인증보유"]))
            except Exception:
                pass

sc = pd.DataFrame(rows, columns=["모형", "가중", "지역", "노출량", "통제", "IRR", "p"])
sc.to_csv(OUT / "t6_spec_curve.csv", index=False, encoding="utf-8-sig")
cnt = sc[sc.모형.str.startswith("count")]
P(f"\n  총 {len(sc)}개 사양 (건수모형 {len(cnt)} + 이진 {len(sc)-len(cnt)})")
P(f"\n  [건수모형 {len(cnt)}개 — 논문의 주 사양]")
P(f"    IRR 중앙값 {cnt.IRR.median():.3f}  범위 [{cnt.IRR.min():.3f}, {cnt.IRR.max():.3f}]")
P(f"    IRR < 1 (보호 방향): {int((cnt.IRR < 1).sum())}/{len(cnt)}")
P(f"    p < 0.05:           {int((cnt.p < .05).sum())}/{len(cnt)}")
P(f"    p < 0.10:           {int((cnt.p < .10).sum())}/{len(cnt)}")
P(f"\n  [이진 로짓 {len(sc)-len(cnt)}개 — 참고]")
bn = sc[~sc.모형.str.startswith("count")]
P(f"    OR 중앙값 {bn.IRR.median():.3f}  |  p<0.05: {int((bn.p < .05).sum())}/{len(bn)}")
P("\n  p값이 가장 큰(약한) 건수 사양 5개:")
for _, x in cnt.sort_values("p", ascending=False).head(5).iterrows():
    P(f"    {x.모형:<12} {x.가중:<5} {x.지역:<5} {x.노출량:<12} {x.통제:<6} IRR {x.IRR:.3f} p={x.p:.3f}")

# ── (2) 무작위화 추론 ──
P("\n" + "=" * 86); P("[2] 무작위화 추론 — 공사규모×공사종류 층 내에서 인증 라벨 셔플"); P("=" * 86)
cols = FULLC + list(reg.columns) + ["인증보유"]
cols = list(dict.fromkeys(cols))
OFF = np.log(N)
def fit_beta(cert):
    dd = d.copy(); dd["인증보유"] = cert
    X = sm.add_constant(z(dd[cols].astype(float)), has_constant="add")
    m = sm.GLM(Ycnt, X, family=sm.families.NegativeBinomial(alpha=1.0),
               offset=OFF, var_weights=W2).fit(scale="X2")
    return m.params["인증보유"]

obs = fit_beta(d["인증보유"].values)
strata = o.공사규모.astype(str) + "_" + o.공사종류.astype(str)
rng = np.random.default_rng(SEED)
NPERM = 500
null = np.empty(NPERM)
cert = d["인증보유"].values.copy()
for b in range(NPERM):
    perm = cert.copy()
    for s in strata.unique():
        idx = np.where(strata.values == s)[0]
        perm[idx] = rng.permutation(perm[idx])
    null[b] = fit_beta(perm)
    if (b + 1) % 100 == 0: P(f"    {b+1}/{NPERM}")
pv = (np.sum(np.abs(null) >= abs(obs)) + 1) / (NPERM + 1)
P(f"\n  관측 beta = {obs:+.4f} (IRR {np.exp(obs):.3f})")
P(f"  귀무분포: 평균 {null.mean():+.4f}, SD {null.std():.4f}")
P(f"  ★무작위화 추론 p = {pv:.4f}   ({'유의' if pv < .05 else '비유의'})")
P(f"  (층 내 셔플이라 규모·공종의 교란 구조를 보존한 채 검정)")

# ── (3) 통제블록 제외 민감도 ──
P("\n" + "=" * 86); P("[3] 통제블록 하나씩 제외 (LOCO)"); P("=" * 86)
blocks = {"공사규모": list(dum["공사규모"].columns), "발주처": list(dum["발주처"].columns),
          "기성공정률": list(dum["기성공정률"].columns), "공사종류": list(dum["공사종류"].columns),
          "지역": list(reg.columns), "외국인비율": ["외국인비율"],
          "안전행동 5종": VB, "타 내부체계": [x for x in VA if x != "인증보유"], "외부개입 3종": VM}
P(f"\n  {'제외 블록':<14} {'IRR':>7} {'p':>8}")
full_cols = list(dict.fromkeys(FULLC + list(reg.columns))) + ["인증보유"]
for nm, blk in blocks.items():
    cc = [c for c in full_cols if c not in blk]
    X = sm.add_constant(z(d[cc].astype(float)), has_constant="add")
    m = sm.GLM(Ycnt, X, family=sm.families.NegativeBinomial(alpha=1.0),
               offset=OFF, var_weights=W2).fit(scale="X2")
    P(f"  {nm:<14} {np.exp(m.params['인증보유']):>7.3f} {m.pvalues['인증보유']:>8.4f}")
X = sm.add_constant(z(d[full_cols].astype(float)), has_constant="add")
m = sm.GLM(Ycnt, X, family=sm.families.NegativeBinomial(alpha=1.0), offset=OFF, var_weights=W2).fit(scale="X2")
P(f"  {'(전체 유지)':<14} {np.exp(m.params['인증보유']):>7.3f} {m.pvalues['인증보유']:>8.4f}")

P("\n✓ 저장: " + str(REPORT))
