# Getting the survey data

The analysis runs on the 10th Korean Occupational Safety and Health Survey, a national
survey of workplaces conducted by the Occupational Safety and Health Research Institute
(OSHRI) and approved by Statistics Korea under approval no. 380004. The microdata are
released as a public-use file. They are not redistributed here.

## Where to get it

The public-use file is distributed through the Korea Occupational Safety and Health
Agency's industrial safety portal, under the section for survey microdata. The 10th
round was fielded in 2021 and released in 2023. The download includes the questionnaire
and a codebook, both of which are worth reading before running anything.

## What to put here

The scripts expect two files in this directory.

```
data/raw_2021.csv        the construction module, 1,502 rows, 181 columns
data/processed_2021.csv  optional; produced by the original binary analysis
```

`raw_2021.csv` is the construction-module extract of the public-use file, saved as CSV
without renaming any column. The scripts read it with CP949 encoding and address
columns by their original questionnaire codes (`Q27_3_1`, `Q4_1`, `Q12_1`, and so on),
so renaming or reordering columns will break them.

`processed_2021.csv` is not needed to reproduce the paper. It carries 1,375 rows and a
binary accident indicator, which is the sample and the outcome definition used in an
earlier version of this work. It is listed here only so that its presence does not
cause confusion: the analysis in the paper uses counts, not a binary indicator, and
1,372 rows, not 1,375.

## Checking that you have the right file

Run `r01_prep_and_inference.py` first. It asserts the row count after each exclusion
step, ending at 1,372. If an assertion fails, the file differs from the one this
analysis was built on, and nothing downstream will reproduce.

Two quick checks you can do by hand:

* `raw_2021.csv` should have 1,502 data rows and 181 columns.
* `Q27_3_1 + Q27_3_2 + Q27_3_3` summed over the 1,486 rows that survive step 1 should
  come to 759, of which 30 belong to the single implausible entry removed at step 2.
