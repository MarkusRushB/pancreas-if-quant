"""Prism-style bar/scatter and longitudinal plots."""

from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

from .io import parse_table
from .stats import analyze_groups, analyze_time_course, group_values
from .style import group_styles, new_axes, prism_style, save_figure


def _check_options(error, p_format):
    if error not in ("sem", "sd"):
        raise ValueError("error must be 'sem' or 'sd'")
    if p_format not in ("stars", "exact"):
        raise ValueError("p_format must be 'stars' or 'exact'")


def _p_label(row, p_format):
    if not np.isfinite(row.p_value):
        return ""
    return f"p={row.p_value:.6g}" if p_format == "exact" else row.stars


def _value_span(lower, upper):
    return upper - lower if upper > lower else max(abs(lower), 1)


def _legend(ax, names, styles, counts, *, compact=False, lines=False):
    handles = []
    for name in names:
        color, marker = styles[name]
        handles.append(Line2D([], [], color=color, marker=marker,
                              markersize=4.6 if compact else 5.2, markeredgewidth=0,
                              linestyle="-" if lines else "None",
                              label=f"{name}(n={counts[name]})"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.23, 0.97) if compact else (1.03, 1),
              borderaxespad=0, fontsize=8.5 if compact else 9, handlelength=1.4,
              handletextpad=0.6, labelspacing=0.65)


def plot_bar_scatter(groups, output, *, summary=None, method="auto", posthoc=None,
                     control=None, title="", ylabel="", error="sem", p_format="stars",
                     compact=False, ylim=None, yticks=None, offsets=None,
                     annotation="", footer=""):
    """Plot group means, biological observations, and applicable comparisons."""
    _check_options(error, p_format)
    if summary is None:
        summary = analyze_groups(groups, method=method, posthoc=posthoc, control=control)
    names = list(groups)
    positions = dict(zip(names, range(len(names))))
    styles = group_styles(names)
    descriptions = summary.descriptives.set_index("group")
    rng = np.random.default_rng(0)
    with prism_style():
        figure, ax = new_axes(compact=compact)
        highest, lowest = 0.0, 0.0
        for name, values in groups.items():
            values = np.asarray(values, dtype=float)
            pos, row = positions[name], descriptions.loc[name]
            if not values.size:
                continue
            color, marker = styles[name]
            width = 0.64 if compact else 0.58
            ax.bar(pos, row["mean"], width=width, facecolor="white", edgecolor=color,
                   linewidth=0.85 if compact else 1.15, zorder=2)
            err = row[error]
            if np.isfinite(err):
                ax.errorbar(pos, row["mean"], yerr=err, fmt="none", color=color,
                            capsize=3.6 if compact else 4.0, linewidth=0.85 if compact else 1,
                            zorder=3)
            shift = (np.asarray(offsets[name]) if offsets and name in offsets else
                     rng.uniform(-width * 0.32, width * 0.32, len(values)))
            ax.scatter(pos + shift, values, color=color, marker=marker, s=22 if compact else 25,
                       linewidths=0, zorder=4)
            err = err if np.isfinite(err) else 0
            highest = max(highest, values.max(), row["mean"] + err)
            lowest = min(lowest, values.min(), row["mean"] - err)

        span = _value_span(lowest, highest)
        if ylim is not None:
            span = ylim[1] - ylim[0]
        level = highest + span * 0.065
        comparisons = list(summary.comparisons.itertuples(index=False))
        if len(comparisons) > 1:
            comparisons = [row for row in comparisons if np.isfinite(row.p_value) and row.p_value < 0.05]
        comparisons.sort(key=lambda row: abs(positions[row.group_b] - positions[row.group_a]))
        tip = 0.105 if compact else 0.04
        bracket_top = None
        for row in comparisons:
            label = _p_label(row, p_format)
            if not label:
                continue
            left, right = sorted((positions[row.group_a], positions[row.group_b]))
            bracket_top = level + span * tip
            ax.plot([left, left, right, right], [level, bracket_top, bracket_top, level],
                    color="black", linewidth=1, solid_capstyle="butt", clip_on=False)
            ax.annotate(label, ((left + right) / 2, bracket_top), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom", fontsize=8)
            level = bracket_top + span * 0.13

        upper = highest + span * 0.14 if bracket_top is None else bracket_top + span * 0.13
        ax.set_ylim(*(ylim or (lowest - span * 0.05 if lowest < 0 else 0, upper)))
        if yticks is not None:
            ax.set_yticks(yticks)
        if compact:
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.set_xlim(-0.66, len(names) - 0.34)
        ax.set_xticks(range(len(names)), names)
        ax.set_ylabel(ylabel, labelpad=2 if compact else 6, fontweight="bold" if compact else "normal")
        if title:
            ax.set_title(title, fontsize=10 if compact else 12, fontweight="bold",
                         pad=12 if compact else 10)
        _legend(ax, names, styles, descriptions["n"], compact=compact)
        if annotation:
            ax.annotate(annotation, (0.5, 1), xycoords="axes fraction", xytext=(0, 5),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
        if footer:
            figure.text(0.5, 0.085 if compact else 0.04, footer, ha="center", va="top",
                        fontsize=6.5, linespacing=1.25)
        save_figure(figure, output)
    return figure


def plot_time_course(data, output, *, result=None, method="auto", posthoc=None,
                     control=None, time_adjustment="bonferroni", title="", xlabel="Time",
                     ylabel="", error="sem", p_format="stars", auc=False, auc_ylabel="AUC"):
    """Plot means by actual time and optionally export a companion AUC panel."""
    _check_options(error, p_format)
    data = parse_table(data, "time")
    if result is None:
        result = analyze_time_course(data, method=method, posthoc=posthoc, control=control,
                                     auc=auc, time_adjustment=time_adjustment)
    if auc and result.auc_summary is None:
        raise ValueError("The supplied time-course result has no AUC analysis")
    names = list(data.group.unique())
    times = np.sort(data.time.unique())
    styles = group_styles(names)
    statistics = result.summary.descriptives
    counts = data.groupby("group").animal_id.nunique()
    with prism_style():
        figure, ax = new_axes(time_course=True)
        point_tops = np.full(len(times), np.nan)
        lower = np.inf
        for name in names:
            series = statistics[statistics.group == name].set_index("time").reindex(times)
            means, errors = series["mean"], series[error]
            color, marker = styles[name]
            ax.errorbar(times, means, yerr=errors, color=color, marker=marker, markersize=5,
                        markeredgewidth=0, linewidth=1.2, elinewidth=1, capsize=3,
                        label=name)
            tops = (means + errors.fillna(0)).to_numpy()
            point_tops = np.fmax(point_tops, tops)
            lower = min(lower, (means - errors.fillna(0)).min())
        upper = float(point_tops.max())
        span = _value_span(lower, upper)
        text_top = upper
        comparisons = result.summary.comparisons
        for index, time in enumerate(times):
            rows = list(comparisons[comparisons.time == time].itertuples(index=False))
            annotations = []
            for row in rows:
                if not np.isfinite(row.p_value) or row.p_value >= 0.05:
                    continue
                label = _p_label(row, p_format)
                if len(names) > 2:
                    label = f"{row.group_a} vs {row.group_b} {label}"
                annotations.append(label)
            if annotations:
                height = point_tops[index] + span * 0.055
                ax.text(time, height, "\n".join(annotations), ha="center", va="bottom",
                        fontsize=8, linespacing=1.1)
                text_top = max(text_top, height + span * 0.085 * len(annotations))
        if len(times) <= 10:
            ax.set_xticks(times)
        ax.margins(x=0.06)
        ax.set_ylim(lower - span * 0.10, text_top + span * 0.10)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        if title:
            ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        _legend(ax, names, styles, counts, lines=True)
        save_figure(figure, output)
    if auc:
        stem = Path(output)
        plot_bar_scatter(group_values(result.auc_values), stem.parent / f"{stem.name}_auc",
                         summary=result.auc_summary, title=f"{title} AUC".strip(),
                         ylabel=auc_ylabel, error=error, p_format=p_format)
    return figure
