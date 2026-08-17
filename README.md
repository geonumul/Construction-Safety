# OHSMS certification and injury rates in Korean construction

This repository holds the analysis code behind a study of the construction module of
the 10th Korean Occupational Safety and Health Survey (Statistics Korea approval
no. 380004). The study asks a narrow question: among the safety arrangements that
Korean construction sites have widely adopted, which ones are associated with lower
injury rates, and which are not.

The analysis is a weighted negative binomial regression of injury counts with a
log-workforce offset, supported by tree-ensemble models used as shape diagnostics.
Everything here runs on the public-use survey file. Nothing depends on data we hold
privately.

---

## Before you start

You need Python 3.10 or newer and the survey microdata. The data are not in this
repository; `data/README.md` explains where to get them and what to name them.

```bash
pip install -r requirements.txt
```

The survey file is encoded in CP949, not UTF-8. The scripts already handle this, but
if you open the CSV in an editor and see broken characters, that is why.

## Running the analysis

Scripts read from `data/` and write plain-text reports to `src/reanalysis/outputs/`.
Run them from the repository root so the relative paths resolve.

Start with the three that produce the numbers reported in the paper:

```bash
python src/reanalysis/r01_prep_and_inference.py    # sample derivation, variable construction
python src/reanalysis/r04_count_model.py           # injury counts with the exposure offset
python src/reanalysis/r27_unstandardized_focal.py  # primary estimates, decomposition, E-values
```

`r01` must run first: it writes `reanalysis_data.csv`, which every later script reads.

Each step of the sample derivation is asserted in code. If `r01` stops with an
assertion error, the input file is not the one this analysis was built on, and the rest
of the pipeline will not reproduce. That is deliberate. A silent mismatch would be
worse than a loud failure.

## What the sample looks like

The survey covers 1,502 construction sites. Seven documented exclusions bring that to
the analytic sample of 1,372 sites, employing 110,521 workers, with 699 recorded
injuries.

| Step | Item | Excluded | Remaining |
|---|---|---|---|
| 0 | Surveyed construction sites | | 1,502 |
| 1 | No valid response on any injury item | 16 | 1,486 |
| 2 | Implausible outcome entry | 1 | 1,485 |
| 3 | Non-response on the safety-department item (`Q6`) | 21 | 1,464 |
| 4 | Unknown committee status (`Q10`, `Q10_1`) | 62 | 1,402 |
| 5 | Structurally missing risk-assessment items (`Q14`) | 24 | 1,378 |
| 6 | Non-response on expert guidance (`Q9`) | 3 | 1,375 |
| 7 | Workforce non-response code 99999 (`Q4`) | 3 | **1,372** |

Step 2 removes a single site reporting 30 fatalities. Step 7 matters more than its size
suggests: the code 99999 was being read as a workforce count, which pushed the foreign
worker share to 100% for three sites.

The outcome is a count of workers injured during 2021, summing three items: injuries
requiring 4 to 89 days of medical care (`Q27_3_1`), 90 days or more (`Q27_3_2`), and
fatalities (`Q27_3_3`). Occupational diseases (`Q27_4_*`) are excluded, because the lag
between exposure, onset, and approval makes them hard to attribute to the management
arrangements of a given year. Hours worked were not collected, so the number of workers
at the site (`Q4_1`) carries the exposure.

## Finding your way around

```
src/reanalysis/          37 analysis scripts, r01 through r36
src/reanalysis/outputs/  the reports those scripts produced for the paper
figures/                 figures as they appear in the manuscript
docs/                    variable definitions and a map from paper to code
data/                    where the survey file goes (see data/README.md)
```

These are the scripts behind numbers that appear in the paper:

| Script | What it does |
|---|---|
| `r01_prep_and_inference.py` | Derives the sample, builds the variables, writes `reanalysis_data.csv` |
| `r04_count_model.py` | Moves the outcome from binary to counts with a log-workforce offset |
| `r08_xai_suite.py` | SHAP importance with bootstrap intervals; 24 interaction permutation tests |
| `r09_aggregate_interaction.py` | One aggregate permutation test across all 24 pairs at once |
| `r12_spec_curve_randinf.py` | Specification curve and randomization inference |
| `r13_power_mde.py` | Smallest interaction the design could have detected |
| `r14_figures_en.py` | Figures |
| `r21_replication_falsification.py` | Manufacturing and service modules, held out during development |
| `r24_final_push.py` | Matching, doubly robust weighting, negative control |
| `r27_unstandardized_focal.py` | Primary estimates on the natural scale, decomposition, E-values |
| `r28_propagate_scale_fix.py` | Housekeeping and inspection gradients on the raw scale |
| `r30_climate_battery.py` | Screening of the remaining survey items |
| `r35_vehicle_route_robustness.py` | Vehicle-route item under prior-year control and randomization inference |

The other scripts are exploratory rounds and intermediate checks. They are here in
full rather than filtered, for the same reason the paper reports all 32 specification
variants instead of a selection: leaving out the rounds that went nowhere would make
the ones that survived look more inevitable than they were.

`docs/manuscript_number_map.md` traces every figure quoted in the paper back to the
script and the line of the report that produces it.

## A few things worth knowing

The reports in `outputs/` are the ones the paper was written from. Re-running a script
overwrites its report, so copy anything you want to keep before you start.

The primary model fixes dispersion at one and uses Pearson-scaled standard errors,
which is a quasi-likelihood choice rather than a fully estimated negative binomial.
Province-clustered standard errors are reported next to it; the point estimate does not
move, the interval does.

SHAP values were computed with `TreeExplainer` without a background dataset, so the
path-dependent algorithm applies. It stays closer to a conditional than to an
interventional expectation and can spread attributions among correlated predictors.
Individual SHAP values should not be read as independent effects.

None of the analyses were pre-registered. What stands in for that is the specification
curve: all 32 variants are reported, not a selection of them.
