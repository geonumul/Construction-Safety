# Where each reported number comes from

Every figure quoted in the paper is traced here to the script that produces it and the
report where it can be read. Values are given as the report prints them; the paper
rounds them.

This page exists so that a reader who doubts a number does not have to re-run the
pipeline to find it.

---

## The certification estimate

| Reported in the paper | As printed in the report | Source |
|---|---|---|
| IRR 0.71, 95% CI 0.51–0.98, p = 0.036 | `인증(집중, 주 분석) IRR 0.709 [0.514, 0.978] p=0.0361` | `r27` §2 |
| IRR 0.73, 95% CI 0.52–1.01 | `인증보유 IRR 0.726 [0.524, 1.005] p=0.0539` | `r27` §1 |
| province-clustered p = 0.010 | `인증(전체, 클러스터 SE) IRR 0.726 [0.568, 0.927] p=0.0103` | `r27` §3 |
| model-free stratified estimator, rate ratio 0.71 | | `r27`, `r12` |

The confidence interval quoted next to 0.73 comes from the model with conventional
standard errors; the p-value next to it comes from the same model refitted with
province-clustered standard errors. The table note in the paper says so.

## Decomposition by configuration

| Reported | As printed | Source |
|---|---|---|
| KOSHA-MS only, IRR 1.05, 95% CI 0.61–1.79 | `KOSHA_only IRR 1.049 [0.614, 1.794] p=0.8600` | `r27` §4 |
| ISO 45001 only, IRR 0.57, 95% CI 0.32–1.00 | `ISO_only IRR 0.568 [0.322, 1.002] p=0.0509` | `r27` §4 |
| Both, IRR 0.66, 95% CI 0.45–0.96, p = 0.032 | `Both IRR 0.656 [0.446, 0.964] p=0.0320` | `r27` §4 |
| Per additional certification, IRR 0.81, p = 0.028 | `인증 개수 IRR 0.807 [0.667, 0.977] p=0.0279` | `r27` §4 |
| Wald contrast, ratio 0.54, p = 0.10 | `ISO_only vs KOSHA_only: 비율비 0.541, z=-1.65, p=0.0989` | `r27` §4 |

## Robustness and validation

| Reported | As printed | Source |
|---|---|---|
| All 32 specification variants protective in direction | | `r12`, `r29` |
| Matching analysis | `1:1 최근접 매칭 0.756 [0.625, 0.915] p=0.0040` | `r24` |
| Negative control (committee adoption), IRR 0.82, 95% CI 0.61–1.10 | `위원회(집중) IRR 0.819 [0.608, 1.104] p=0.1908` | `r27` §6 |
| E-values 2.17 and 1.17 | `점추정 E-value = 2.17 / CI 경계 E-value = 1.17` | `r27` §8 |
| Validation sectors, IRR 0.74, p = 0.03, 5,774 establishments | `홀드아웃(제조+서비스) 통합 IRR 0.739 [0.566, 0.964] p=0.0260` | `r27` §7 |

The E-values follow from the primary estimate directly. For a rate ratio of 0.709,
the point-estimate E-value is 1/0.709 + sqrt(1/0.709 x (1/0.709 - 1)) = 2.17, and the
same formula applied to the interval bound 0.978 gives 1.17.

## Adoption indicators and practice ratings

| Reported | As printed | Source |
|---|---|---|
| Risk-assessment documentation, IRR 0.97, 95% CI 0.76–1.24 | `위험성평가수준 IRR 0.967 [0.756, 1.236] p=0.7882` | `r27` §1 |
| Housekeeping at or below midpoint, IRR 1.53, 95% CI 1.12–2.09, p = 0.008 | `(a) 노출만 IRR 1.530 [1.117, 2.094] p=0.0080` | `r28` |
| Attenuation with site characteristics, IRR 1.32 | `(b) + 현장통제·지역·hz IRR 1.316 [0.945, 1.832]` | `r28` |
| Certification as highest-ranked variable, mean SHAP 0.183, 95% CI 0.096–0.277 | `인증보유 0.18308 [0.09613, 0.27703]` | `r08` |

## External interventions and moderation

| Reported | As printed | Source |
|---|---|---|
| Inspection unadjusted, IRR 1.42, 95% CI 1.10–1.84, p = 0.008 | `(a) 노출만 (원시) IRR 1.421 [1.096, 1.842] p=0.0080` | `r28` |
| Inspection under site controls, IRR 1.07, 95% CI 0.81–1.41 | `(b) + 현장통제·지역·hz IRR 1.069 [0.809, 1.412] p=0.6399` | `r28` |
| Aggregate permutation p = 0.82 | `순열 p = 0.8209 → 조절효과 근거 부족` | `r09` |
| Two of 24 pairs below p = 0.05, none surviving FDR correction | `순열 p<0.05: 2쌍 \| BH(FDR 0.05) 통과: 0쌍` | `r08` |
| 80% power only for interaction rate ratios of about 2.0 or larger | | `r13` |

## Screening of the remaining items

| Reported | As printed | Source |
|---|---|---|
| Vehicle-route separation under prior-year control, IRR 0.82, p = 0.002 | `차량통로구분 → 2021 \| 2020통제 IRR 0.819 [0.720, 0.932] p=0.0024` | `r35` |
| Randomization inference, p = 0.004 | `무작위화 추론 p=0.0040 (n_perm=500)` | `r35` |
| Crude rate falling from 1.08 to 0.60 per 100 workers | | `r30` |

---

## Sample and descriptive figures

The sample derivation is asserted step by step in `r01`, ending at 1,372 sites. The
descriptive table in the paper splits those into 438 certified and 934 uncertified
sites, employing 55,718 and 54,803 workers and recording 260 and 439 injuries. The
crude rates quoted in the text, 0.47 and 0.80 per 100 workers, follow from those four
numbers.
