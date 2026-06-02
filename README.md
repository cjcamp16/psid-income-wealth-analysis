# PSID Income & Wealth Panel Analysis

A panel-data study of income and wealth inequality in the United States using the
Panel Study of Income Dynamics (PSID). The pipeline loads a raw PSID extract,
builds a tidy long-format panel across survey waves (1999 onward), cleans and
recodes demographic variables, and then runs a series of analyses on
distributions, inequality measures, regression determinants, life-cycle profiles,
and structural change in the wealth/income relationship.

## Selected results

| Wealth inequality over time | Wealth-to-income ratio |
|---|---|
| ![Wealth Gini by year](figures/q2_gini_over_time.png) | ![Median wealth-to-income ratio over time](figures/q1_wir_over_time.png) |

> Wealth is roughly twice as unequal as income (wealth Gini ~0.85 vs income Gini ~0.45), and the median wealth-to-income ratio rose from 1.25 to 2.05 across the panel.

## What it does

- **Distributions & inequality** — pooled and by-year KDEs of log income and log
  wealth, Gini coefficients, and top-10% shares over time.
- **Determinants** — OLS regressions of log income / log wealth on age, age²,
  education, race, marital status, and employment, with coefficient trends across
  waves.
- **Demographics** — income and wealth gaps by race, education, and marital status
  over time.
- **Life-cycle dynamics** — age profiles of income and wealth by survey year.
- **Structural change** — analysis of the wealth-to-income ratio (WIR) and its
  breaks over time.

Outputs are written to `tables/` (CSV summaries and regression coefficients) and
`figures/` (PNG plots).

## Tech stack

- **Language:** Python 3
- **Libraries:** pandas, numpy, statsmodels, matplotlib, seaborn

## Data

This project uses **PSID microdata**, which is distributed under a license that
**prohibits public redistribution of record-level data**. For that reason the raw
extract (`data_raw/`) and the cleaned record-level panels (`data_clean/`) are
**git-ignored and not included in this repository**. Only the analysis scripts and
the aggregated `tables/` and `figures/` are tracked.

To reproduce the analysis you must obtain your own PSID extract from
[psidonline.isr.umich.edu](https://psidonline.isr.umich.edu/) and place it at
`data_raw/J359602.csv` (or update the path in `scripts/01_load_data.py`). The
expected variable mapping is described by the build step in
`scripts/02_build_variable_map.py`.

## How to run

```bash
# 1. Create an environment and install dependencies
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install pandas numpy statsmodels matplotlib seaborn

# 2. Place your PSID extract at data_raw/J359602.csv

# 3. Run the pipeline in order (scripts read/write relative to the repo root)
python scripts/01_load_data.py
python scripts/02_build_variable_map.py
python scripts/03_reshape_long.py
python scripts/04_clean_variables.py
python scripts/05_validate_panel.py
python scripts/06_distributions_inequality.py
python scripts/07_regressions_determinants.py
python scripts/08_demographics_inequality.py
python scripts/09_lifecycle_dynamics.py
python scripts/10_structural_change_wir.py
```

Scripts are numbered and meant to run in sequence; later stages depend on the
cleaned panel produced by the earlier ones.
