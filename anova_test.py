"""One-way ANOVA with assumption checks and Tukey HSD post-hoc comparisons.

Reads a tidy CSV with one row per observation: a column naming the group and a
column holding the numeric measurement.

    python anova_test.py data/bladder_volumes.csv --group treatment --value volume_ml
"""

import argparse
import itertools
import math
import sys

import pandas as pd
from scipy import stats


def load(path, group_col, value_col):
    df = pd.read_csv(path)
    missing = [c for c in (group_col, value_col) if c not in df.columns]
    if missing:
        raise SystemExit(
            f"column(s) {missing} not in {path}; found {list(df.columns)}"
        )
    df = df[[group_col, value_col]].dropna()
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    df = df.dropna()
    if df[group_col].nunique() < 2:
        raise SystemExit("need at least two groups to run an ANOVA")
    return df


def descriptives(df, group_col, value_col):
    d = df.groupby(group_col)[value_col].agg(["count", "mean", "std", "min", "max"])
    d["sem"] = d["std"] / d["count"] ** 0.5
    return d


def assumptions(samples):
    """Shapiro-Wilk per group (normality) and Levene (equal variances)."""
    normality = {}
    for name, values in samples.items():
        if len(values) >= 3:
            w, p = stats.shapiro(values)
            normality[name] = (w, p)
        else:
            normality[name] = (float("nan"), float("nan"))
    levene_w, levene_p = stats.levene(*samples.values(), center="median")
    return normality, (levene_w, levene_p)


def tukey_hsd(samples, alpha=0.05):
    """Pairwise Tukey HSD using the studentized range distribution."""
    names = list(samples)
    counts = [len(samples[n]) for n in names]
    means = {n: sum(samples[n]) / len(samples[n]) for n in names}
    k, total = len(names), sum(counts)
    dof = total - k
    ss_within = sum(
        (v - means[n]) ** 2 for n in names for v in samples[n]
    )
    ms_within = ss_within / dof

    rows = []
    for a, b in itertools.combinations(names, 2):
        na, nb = len(samples[a]), len(samples[b])
        se = math.sqrt(ms_within / 2 * (1 / na + 1 / nb))
        diff = means[a] - means[b]
        q = abs(diff) / se if se else float("inf")
        p = stats.studentized_range.sf(q, k, dof)
        crit = stats.studentized_range.ppf(1 - alpha, k, dof) * se
        rows.append(
            {
                "group_a": a,
                "group_b": b,
                "mean_diff": diff,
                "ci_low": diff - crit,
                "ci_high": diff + crit,
                "p_adj": p,
                "reject_h0": bool(p < alpha),
            }
        )
    return pd.DataFrame(rows)


def eta_squared(samples):
    all_values = [v for vals in samples.values() for v in vals]
    grand = sum(all_values) / len(all_values)
    ss_total = sum((v - grand) ** 2 for v in all_values)
    ss_between = sum(
        len(vals) * (sum(vals) / len(vals) - grand) ** 2 for vals in samples.values()
    )
    return ss_between / ss_total if ss_total else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv")
    ap.add_argument("--group", default="group")
    ap.add_argument("--value", default="value")
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args(argv)

    df = load(args.csv, args.group, args.value)
    samples = {
        name: sub[args.value].tolist()
        for name, sub in df.groupby(args.group, sort=True)
    }

    print("Descriptive statistics")
    print(descriptives(df, args.group, args.value).round(3).to_string(), end="\n\n")

    normality, (lev_w, lev_p) = assumptions(samples)
    print("Assumption checks")
    for name, (w, p) in normality.items():
        note = "" if p >= args.alpha or math.isnan(p) else "  <- non-normal"
        print(f"  Shapiro-Wilk {name}: W={w:.4f} p={p:.4f}{note}")
    print(f"  Levene (median-centred): W={lev_w:.4f} p={lev_p:.4f}")
    if lev_p < args.alpha:
        print("  Variances differ; Welch's ANOVA below is the one to trust.")
    print()

    f_stat, p_value = stats.f_oneway(*samples.values())
    k = len(samples)
    dof_between, dof_within = k - 1, sum(map(len, samples.values())) - k
    print("One-way ANOVA")
    print(f"  F({dof_between}, {dof_within}) = {f_stat:.4f}, p = {p_value:.6f}")
    print(f"  eta^2 = {eta_squared(samples):.4f}")

    welch = stats.alexandergovern(*samples.values())
    print(f"  Welch/Alexander-Govern: A = {welch.statistic:.4f}, p = {welch.pvalue:.6f}")

    kw = stats.kruskal(*samples.values())
    print(f"  Kruskal-Wallis (non-parametric): H = {kw.statistic:.4f}, p = {kw.pvalue:.6f}")
    print()

    if p_value < args.alpha:
        print(f"Tukey HSD post-hoc (alpha = {args.alpha})")
        print(tukey_hsd(samples, args.alpha).round(4).to_string(index=False))
    else:
        print(
            f"Omnibus p >= {args.alpha}; no evidence of a group difference, "
            "post-hoc comparisons skipped."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
