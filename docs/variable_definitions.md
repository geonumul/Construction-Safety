# Variable definitions

Every analysis variable is built from questionnaire items by `r01_prep_and_inference.py`.
This page records which item goes into which variable, so that a reader can check the
construction against the codebook without reading the code.

Korean variable names are kept as they appear in the code. Renaming them would break
the mapping to the reports in `outputs/`, which are the files the paper was written
from.

## Outcome and exposure

| Variable | Items | Construction |
|---|---|---|
| `사고건수` (injury count) | `Q27_3_1`, `Q27_3_2`, `Q27_3_3` | Sum of injuries requiring 4–89 days of care, 90 days or more, and fatalities, all for 2021 |
| `종사자수` (workforce) | `Q4_1` | Average number of workers at the site in a week |
| `log종사자수` | | Natural log of the above; enters every model as an offset |

Occupational diseases (`Q27_4_*`) are excluded. The 2020 items (`Q27_1_*`) are used only
for the prior-year adjustment in robustness checks.

## Internal management system

| Variable | Items | Construction |
|---|---|---|
| `안전조직수준` | `Q6`, `Q7_1` | 1 if the site has a safety organization or a staff member whose main duty is safety and health management |
| `위원회수준` | `Q10`, `Q10_1` | 1 if an OHS committee operates **and** its resolutions are followed up until resolved |
| `인증보유` | `Q12_1`, `Q12_2` | 1 if the site holds KOSHA-MS or ISO 45001, or both |

The committee variable requires both operation and follow-through. A committee that
exists on paper without the second condition is coded 0. That choice matters for the
negative-control comparison, where committee adoption is used as an exposure that
shares certification's selection profile.

Certification is also decomposed into three configurations: KOSHA-MS only, ISO 45001
only, and both.

## On-site practice

| Variable | Items | Construction |
|---|---|---|
| `위험성평가수준` | `Q14`, `Q14_2_2` | 0 if no risk assessment; 1 if conducted without worker participation; 2 if conducted with worker participation |
| `교육훈련도움` | `Q16_10` | Perceived usefulness of safety training, 1–5 |
| `정리정돈상태` | `Q16_14` | Housekeeping, 1–5 |
| `작업중지권` | `Q16_17` | Workers' ability to refuse unsafe work, 1–5 |
| `작업반장기여` | `Q17_4` | Foreman's contribution to safety, 1–5 |

The four rating items share a single respondent, which is one reason the paper rests its
main finding on certification, an externally verifiable fact, rather than on these
scales.

## External interventions

| Variable | Item | Construction |
|---|---|---|
| `전문지도` | `Q9` | 1 if the site receives mandated technical guidance from a construction accident prevention agency |
| `고용노동부감독` | `Q30` | 1 if the site received labor inspection |
| `안전보건공단지원` | `Q31` | 1 if the site received support from the public safety agency |

## Site controls

| Variable | Item | Construction |
|---|---|---|
| `공사규모` | `SQ2` | Construction cost class; the top two categories are merged, giving four strata |
| `발주처` | `Q1_4` | Client type, collapsed to three groups |
| `기성공정률` | `Q1_5` | Progress stage |
| `공사종류` | `Q2` | Project type, collapsed to seven groups |
| `외국인비율` | `Q4_3` / `Q4_1` | Foreign workers as a percentage of the workforce |
| `지역` | `SQ3` | Province, 17 indicators |

The foreign worker share is where the 99999 non-response code did the most damage
before it was caught. Dividing 99999 by 99999 gives 100%, so three sites appeared to be
staffed entirely by foreign workers. Those three are removed at step 7 of the sample
derivation.

## Reference categories

Dummy variables drop one category as the reference: construction cost class 2, client
type 2, progress stage 3, project type 7, and Seoul for province.
