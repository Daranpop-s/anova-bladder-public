# anova-bladder-public

One-way ANOVA for bladder measurement data, with assumption checks and Tukey HSD
post-hoc comparisons.

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
python anova_test.py data/bladder_volumes.csv --group treatment --value volume_ml
```

The input is a tidy CSV: one row per observation, one column naming the group and
one column holding the numeric measurement. Rows with missing or non-numeric
measurements are dropped.

Options: `--group` (default `group`), `--value` (default `value`), `--alpha`
(default `0.05`).

## What it reports

- Per-group count, mean, standard deviation, range, and standard error.
- Shapiro-Wilk per group and Levene's test (median-centred) for the normality and
  equal-variance assumptions.
- The one-way ANOVA F statistic with eta-squared, alongside Alexander-Govern
  (the Welch-style test to use when variances differ) and Kruskal-Wallis (the
  non-parametric fallback).
- Tukey HSD pairwise differences with confidence intervals and adjusted p-values,
  printed only when the omnibus test is significant.

## Example data

`data/bladder_volumes.csv` is **synthetic** — 20 simulated subjects per arm
(control, low dose, high dose) drawn from normal distributions. It exists so the
script runs out of the box and is not from any study.

## Tests

```bash
pytest test_anova.py
```
