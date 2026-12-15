"""Independent-group tests and per-animal trapezoidal integration."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import integrate, stats
from statsmodels.stats.multitest import multipletests

from .io import parse_table

TWO_GROUP_METHODS = ("student", "welch", "mannwhitney")
MULTI_GROUP_METHODS = ("anova", "kruskal")
POSTHOC_METHODS = {
    "anova": ("tukey", "dunnett"),
    "kruskal": ("dunn", "mannwhitney"),
}
COMPARISON_COLUMNS = (
    "group_a", "group_b", "method", "statistic", "p_raw", "p_value",
    "stars", "cohen_d", "adjustment", "note",
)


@dataclass(frozen=True)
class StatisticalSummary:
    descriptives: pd.DataFrame
    omnibus: pd.DataFrame
    comparisons: pd.DataFrame


@dataclass(frozen=True)
class TimeCourseSummary:
    summary: StatisticalSummary
    auc_values: pd.DataFrame | None = None
    auc_summary: StatisticalSummary | None = None


def significance_label(p):
    """Use strict GraphPad-style thresholds and label undefined tests NA."""
    if not np.isfinite(p):
        return "NA"
    for limit, label in ((0.0001, "****"), (0.001, "***"), (0.01, "**"), (0.05, "*")):
        if p < limit:
            return label
    return "ns"


def group_values(data):
    """Return numeric arrays in the input's group order."""
    return {name: rows.value.to_numpy(dtype=float)
            for name, rows in data.groupby("group", sort=False)}


def _describe(name, values):
    n = len(values)
    sd = values.std(ddof=1) if n > 1 else np.nan
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    shapiro = stats.shapiro(values).pvalue if 3 <= n <= 5000 and np.ptp(values) else np.nan
    return dict(group=name, n=n, mean=values.mean(), sd=sd, sem=sd / np.sqrt(n),
                median=median, q1=q1, q3=q3, iqr=q3 - q1, shapiro_p=shapiro)


def _comparison(a, b, method, result, summaries, adjustment="none",
                p_raw=None, note=""):
    statistic, p = result
    sa, sb = summaries[a], summaries[b]
    d = np.nan
    if min(sa["n"], sb["n"]) >= 2:
        df_a, df_b = sa["n"] - 1, sb["n"] - 1
        pooled = np.sqrt((df_a * sa["sd"]**2 + df_b * sb["sd"]**2) / (df_a + df_b))
        if pooled > 0:
            d = (sa["mean"] - sb["mean"]) / pooled
    if p_raw is None:
        p_raw = p if adjustment == "none" else np.nan
    return dict(group_a=a, group_b=b, method=method, statistic=statistic,
                p_raw=p_raw, p_value=p, stars=significance_label(p), cohen_d=d,
                adjustment=adjustment, note=note)


def _mannwhitney(a, b):
    # All permutations have the same U when every observation is tied.
    if not np.ptp(np.concatenate((a, b))):
        return len(a) * len(b) / 2, 1.0
    return stats.mannwhitneyu(a, b, alternative="two-sided")


def _two_group_test(arrays, method, descriptions):
    if method == "mannwhitney":
        return _mannwhitney(*arrays), ""
    if min(map(len, arrays)) < 2 or not any(np.ptp(values) for values in arrays):
        return (np.nan, np.nan), "t-test requires n >= 2 and nonzero variance in at least one group"
    sample_stats = [row[key] for row in descriptions for key in ("mean", "sd", "n")]
    return stats.ttest_ind_from_stats(*sample_stats, equal_var=method == "student"), ""


def _rank_posthoc(names, arrays, method):
    pairs = list(combinations(range(len(names)), 2))
    if method == "dunn":
        pooled = np.concatenate(arrays)
        sizes = np.array([len(values) for values in arrays])
        rank_groups = np.split(stats.rankdata(pooled), np.cumsum(sizes)[:-1])
        mean_ranks = [ranks.mean() for ranks in rank_groups]
        n = len(pooled)
        _, ties = np.unique(pooled, return_counts=True)
        ties = ties.astype(float)
        variance = n * (n + 1) / 12 - np.sum(ties**3 - ties) / (12 * (n - 1))
        statistics = [(mean_ranks[i] - mean_ranks[j]) /
                      np.sqrt(variance * (1 / sizes[i] + 1 / sizes[j]))
                      if variance > 0 else 0.0 for i, j in pairs]
        raw = 2 * stats.norm.sf(np.abs(statistics))
    else:
        results = [_mannwhitney(arrays[i], arrays[j]) for i, j in pairs]
        statistics, raw = zip(*results)
    adjusted = multipletests(raw, method="holm")[1]
    return list(zip(pairs, statistics, raw, adjusted))


def _anova_posthoc(names, arrays, method, control):
    if method == "tukey":
        result = stats.tukey_hsd(*arrays)
        return [(i, j, result.statistic[i, j], result.pvalue[i, j])
                for i, j in combinations(range(len(names)), 2)]

    reference = names.index(control) if control is not None else 0
    others = [i for i in range(len(names)) if i != reference]
    # The fixed seed stabilizes SciPy's numerical integration across repeated runs.
    result = stats.dunnett(*(arrays[i] for i in others), control=arrays[reference],
                           rng=np.random.default_rng(0))
    # SciPy signs the statistic as treatment minus control. Report a minus b.
    return [(reference, i, -statistic, p)
            for i, statistic, p in zip(others, result.statistic, result.pvalue)]


def _validate_methods(names, method, posthoc, control, alpha):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    allowed = TWO_GROUP_METHODS if len(names) == 2 else MULTI_GROUP_METHODS
    if method not in ("auto", *allowed):
        raise ValueError(f"With {len(names)} groups, --method must be auto or one of {allowed}")
    candidates = tuple(test for tests in POSTHOC_METHODS.values() for test in tests)
    if posthoc and (len(names) == 2 or posthoc not in POSTHOC_METHODS.get(method, candidates)):
        raise ValueError("Post-hoc method is incompatible with the group count or omnibus test")
    if control is not None and (posthoc != "dunnett" or control not in names):
        raise ValueError("control must name an input group and requires Dunnett post-hoc testing")


def analyze_groups(groups, *, method="auto", posthoc=None, control=None, alpha=0.05):
    """Analyze an ordered mapping of group names to finite independent values."""
    names = list(groups)
    arrays = [np.asarray(groups[name], dtype=float) for name in names]
    if len(arrays) < 2 or any(a.ndim != 1 or not len(a) or not np.isfinite(a).all()
                              for a in arrays):
        raise ValueError("Expected at least two nonempty groups of finite one-dimensional values")
    _validate_methods(names, method, posthoc, control, alpha)

    descriptives = {name: _describe(name, a) for name, a in zip(names, arrays)}
    normal = all(row["shapiro_p"] >= alpha for row in descriptives.values())
    spread = [np.abs(a - np.median(a)) for a in arrays]
    levene = np.nan
    if min(map(len, arrays)) >= 2 and any(np.ptp(a) for a in spread):
        levene = stats.levene(*arrays, center="median").pvalue
    equal_var = bool(levene >= alpha)
    note = ""
    if method == "auto":
        if len(arrays) == 2:
            method = ("student" if equal_var else "welch") if normal else "mannwhitney"
            note = "Auto-selected using Shapiro–Wilk and median-centered Levene"
        elif posthoc:
            method = next(m for m, tests in POSTHOC_METHODS.items() if posthoc in tests)
            note = "Omnibus test selected to match the requested post-hoc test"
        else:
            method = "anova" if normal and equal_var else "kruskal"
            note = "Auto-selected using Shapiro–Wilk and median-centered Levene"

    if len(arrays) == 2:
        result, reason = _two_group_test(arrays, method, descriptives.values())
        comparisons = [_comparison(*names, method, result, descriptives, note=reason)]
    elif method == "anova":
        posthoc = posthoc or "tukey"
        if min(map(len, arrays)) < 2 or not any(np.ptp(a) for a in arrays):
            result = (np.nan, np.nan)
            reason = "ANOVA requires n >= 2 per group and positive pooled variance"
            note = ". ".join(filter(None, [note, reason]))
            if posthoc == "dunnett":
                idx = names.index(control) if control is not None else 0
                pairs = [(idx, i) for i in range(len(names)) if i != idx]
            else:
                pairs = combinations(range(len(names)), 2)
            posthoc_results = [(i, j, np.nan, np.nan) for i, j in pairs]
        else:
            result = stats.f_oneway(*arrays)
            reason = ""
            posthoc_results = _anova_posthoc(names, arrays, posthoc, control)
        comparisons = [_comparison(names[i], names[j], posthoc, (stat, p), descriptives,
                                   adjustment=posthoc, note=reason)
                       for i, j, stat, p in posthoc_results]
    else:
        posthoc = posthoc or "dunn"
        result = stats.kruskal(*arrays) if np.ptp(np.concatenate(arrays)) else (0.0, 1.0)
        comparisons = [_comparison(names[i], names[j], posthoc, (stat, p), descriptives,
                                   adjustment="holm", p_raw=raw)
                       for (i, j), stat, raw, p in _rank_posthoc(names, arrays, posthoc)]

    stat, p = result
    omnibus = pd.DataFrame([dict(method=method, statistic=stat, p_value=p,
                                stars=significance_label(p), levene_p=levene,
                                selection_alpha=alpha, note=note)])
    return StatisticalSummary(pd.DataFrame(descriptives.values()), omnibus,
                              pd.DataFrame(comparisons, columns=COMPARISON_COLUMNS))


def analyze_time_course(data, *, method="auto", posthoc=None, control=None,
                        alpha=0.05, auc=False, time_adjustment="bonferroni"):
    """Compare groups at each time and optionally integrate each individual curve."""
    data = parse_table(data, "time")
    group_names = list(data.group.unique())
    if len(group_names) < 2:
        raise ValueError("Time-course comparison requires at least two groups")
    if time_adjustment not in ("none", "bonferroni"):
        raise ValueError("time_adjustment must be 'none' or 'bonferroni'")
    _validate_methods(group_names, method, posthoc, control, alpha)
    times = np.sort(data.time.unique())
    options = dict(method=method, posthoc=posthoc, control=control, alpha=alpha)
    auc_values = auc_summary = None
    if auc:
        if len(times) < 2:
            raise ValueError("AUC requires at least two distinct time points")
        records = []
        for (group, animal), rows in data.groupby(["group", "animal_id"], sort=False):
            rows = rows.sort_values("time")
            if not np.array_equal(rows.time.to_numpy(), times):
                raise ValueError(f"AUC requires a complete common time grid. Missing time for {group}/{animal}")
            records.append((animal, group, integrate.trapezoid(rows.value, x=rows.time)))
        auc_values = pd.DataFrame(records, columns=["animal_id", "group", "value"])
        auc_summary = analyze_groups(group_values(auc_values), **options)

    desc, tests, pairs = [], [], []
    for time, rows in data.groupby("time", sort=True):
        by_group = group_values(rows)
        ordered = {name: by_group[name] for name in group_names if name in by_group}
        if len(ordered) < len(group_names):
            desc.append(pd.DataFrame([_describe(name, a) for name, a in ordered.items()])
                        .assign(time=time))
            tests.append(pd.DataFrame([dict(method=None, statistic=np.nan, p_value=np.nan,
                                            stars="NA", levene_p=np.nan, selection_alpha=alpha,
                                            note="One or more groups missing", time=time,
                                            p_within_time=np.nan)]))
            continue
        frame = analyze_groups(ordered, **options)
        desc.append(frame.descriptives.assign(time=time))
        tests.append(frame.omnibus.assign(time=time, p_within_time=frame.omnibus.p_value))
        pairs.append(frame.comparisons.assign(time=time, p_within_time=frame.comparisons.p_value))

    omnibus = pd.concat(tests, ignore_index=True)
    comparisons = (pd.concat(pairs, ignore_index=True) if pairs else
                   pd.DataFrame(columns=[*COMPARISON_COLUMNS, "time", "p_within_time"]))
    for frame in (omnibus, comparisons):
        frame["time_adjustment"] = time_adjustment
        if time_adjustment == "bonferroni" and "p_within_time" in frame:
            frame["p_value"] = (frame.p_within_time * len(times)).clip(upper=1)
            frame["stars"] = frame.p_value.map(significance_label)
    summary = StatisticalSummary(pd.concat(desc, ignore_index=True), omnibus, comparisons)
    return TimeCourseSummary(summary, auc_values, auc_summary)
