"""Command-line entry point for reproducible statistics and Prism-style figures."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .io import TIME_FIELDS, parse_table, read_table, write_reports
from .plots import plot_bar_scatter, plot_time_course
from .stats import MULTI_GROUP_METHODS, TWO_GROUP_METHODS, analyze_groups, analyze_time_course, group_values

ROOT = Path(__file__).resolve().parent.parent


def _publish(directory, build):
    """Build the full report before replacing any existing output files."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prism-", dir=directory) as staging:
        build(Path(staging))
        for path in sorted(Path(staging).iterdir()):
            path.replace(directory / path.name)


def _demo(directory):
    """Generate synthetic bar-scatter and time-course (IPGTT/AUC) demo figures."""
    groups = {
        "Control": [1.45, 1.32, 0.96, 0.55, 0.44],
        "Treatment": [1.62, 1.38, 1.27, 1.19, 1.11],
    }
    title = r"Lineage-Tracing Reporter$^+$ Cohort (Synthetic)"

    def bar_scatter(stage):
        data = parse_table(pd.DataFrame(
            [(group, value) for group, values in groups.items() for value in values],
            columns=["group", "value"]))
        report = analyze_groups(groups, method="student")
        plot_bar_scatter(
            groups, stage / "bar_scatter_demo", summary=report, title=title,
            ylabel="Positive cell area\n(% of tissue area)", error="sd", compact=True,
            ylim=(0, 2), yticks=np.arange(0, 2.1, 0.5),
            offsets={"Control": [-0.16, 0.16, 0, -0.16, 0.16],
                     "Treatment": [-0.16, 0.16, 0, -0.16, 0.16]},
        )
        write_reports(stage, data, report)

    def ipgtt(stage):
        rng = np.random.default_rng(17)
        time = [0, 15, 30, 60, 90, 120]
        profiles = {
            "Control": [7.3, 14.0, 18.4, 15.2, 11.6, 8.6],
            "Treatment": [7.2, 13.1, 15.2, 11.4, 9.1, 7.8],
        }
        rows = []
        for group, means in profiles.items():
            for animal in range(1, 7):
                measurements = np.asarray(means) + rng.normal(0, 0.38) + rng.normal(0, 0.48, len(time))
                rows.extend((f"{group}-{animal:02}", group, t, v)
                            for t, v in zip(time, measurements))
        data = pd.DataFrame(rows, columns=TIME_FIELDS)
        result = analyze_time_course(data, method="welch", auc=True)
        plot_time_course(data, stage / "ipgtt", result=result, title="IPGTT (Synthetic)",
                         xlabel="Time (min)", ylabel="Blood glucose (mmol/L)",
                         auc=True, auc_ylabel="Glucose AUC (mmol·min/L)")
        write_reports(stage, data, result.summary, auc_values=result.auc_values,
                      auc_summary=result.auc_summary)

    _publish(directory / "bar_scatter", bar_scatter)
    _publish(directory / "ipgtt", ipgtt)


def _parser():
    parser = argparse.ArgumentParser(description="Statistical analysis and Prism-style figures")
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--input", "-i", type=Path, help="Input XLSX or UTF-8 CSV")
    sources.add_argument("--demo", action="store_true", help="Generate synthetic bar-scatter and IPGTT demos")
    parser.add_argument("--output", "-o", type=Path, help="Output directory")
    parser.add_argument("--layout", choices=("auto", "wide", "long", "time"), default="auto")
    parser.add_argument("--sheet", default="0", help="Excel worksheet name or zero-based index")
    parser.add_argument("--method", choices=("auto", *TWO_GROUP_METHODS, *MULTI_GROUP_METHODS),
                        default="auto")
    parser.add_argument("--posthoc", choices=("tukey", "dunnett", "dunn", "mannwhitney"))
    parser.add_argument("--control", help="Dunnett control group (default: first group)")
    parser.add_argument("--error", choices=("sem", "sd"), default="sem")
    parser.add_argument("--p-format", choices=("stars", "exact"), default="stars")
    parser.add_argument("--title", default="")
    parser.add_argument("--xlabel", default="Time")
    parser.add_argument("--ylabel", default="")
    parser.add_argument("--auc-ylabel", default="AUC")
    parser.add_argument("--auc", action="store_true", help="Integrate complete subject time courses")
    parser.add_argument("--time-adjustment", choices=("bonferroni", "none"), default="bonferroni")
    parser.add_argument("--stats-only", action="store_true", help="Write tables without charts")
    return parser


def _analyze(args, directory):
    sheet = int(args.sheet) if args.sheet.isdecimal() else args.sheet
    data = read_table(args.input, layout=args.layout, sheet=sheet)
    test_options = dict(method=args.method, posthoc=args.posthoc, control=args.control)
    plot_options = dict(title=args.title, ylabel=args.ylabel, error=args.error, p_format=args.p_format)

    if "time" in data.columns:
        result = analyze_time_course(data, **test_options, auc=args.auc,
                                     time_adjustment=args.time_adjustment)

        def build(stage):
            write_reports(stage, data, result.summary, auc_values=result.auc_values,
                          auc_summary=result.auc_summary)
            if not args.stats_only:
                plot_time_course(data, stage / "time_course", result=result, **plot_options,
                                 xlabel=args.xlabel, auc=args.auc, auc_ylabel=args.auc_ylabel)

    else:
        if args.auc:
            raise ValueError("--auc requires a time-course table")
        groups = group_values(data)
        result = analyze_groups(groups, **test_options)

        def build(stage):
            write_reports(stage, data, result)
            if not args.stats_only:
                plot_bar_scatter(groups, stage / "bar_scatter", summary=result, **plot_options)

    _publish(directory, build)


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    directory = args.output or ROOT / "outputs" / ("demo" if args.demo else args.input.stem)
    try:
        if args.demo:
            _demo(directory)
        else:
            _analyze(args, directory)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(f"Outputs: {directory.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
