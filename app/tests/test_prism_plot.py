import csv

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook
from PIL import Image
from scipy import stats

from prism_plot.cli import main
from prism_plot.io import parse_table, read_table, write_reports
from prism_plot.plots import plot_bar_scatter, plot_time_course
from prism_plot.stats import analyze_groups, analyze_time_course, significance_label


@pytest.fixture
def groups():
    return {"NC": [1, 2, 2.5, 4, 5], "13": [2, 3, 3.5, 5, 6]}


@pytest.fixture
def course():
    return pd.DataFrame(
        [(f"{i:02}", g, t, i + scale * t)
         for g, scale in [("NC", 2), ("13", 1)]
         for i in range(1, 5) for t in [0, 2, 5]],
        columns=["animal_id", "group", "time", "value"],
    )


@pytest.mark.parametrize("method", ["student", "welch", "mannwhitney"])
def test_two_group_stats(groups, method):
    left, right = groups.values()
    result = analyze_groups(groups, method=method)
    row = result.comparisons.iloc[0]
    expected = (stats.mannwhitneyu(left, right) if method == "mannwhitney"
                else stats.ttest_ind(left, right, equal_var=method == "student"))
    assert row.p_value == pytest.approx(expected.pvalue)
    assert row.statistic == pytest.approx(expected.statistic)
    assert row.cohen_d == pytest.approx(-1 / np.std(left, ddof=1))
    assert result.descriptives.loc[0, "sem"] == pytest.approx(np.std(left, ddof=1) / np.sqrt(5))
    assert result.descriptives.loc[0, "iqr"] == pytest.approx(2)
    assert result.descriptives.loc[0, "shapiro_p"] == pytest.approx(stats.shapiro(left).pvalue)
    assert result.omnibus.loc[0, "levene_p"] == pytest.approx(stats.levene(left, right).pvalue)


def test_auto_selection_and_small_or_constant_data(groups):
    assert analyze_groups(groups).comparisons.loc[0, "method"] == "student"
    quantiles = stats.norm.ppf((np.arange(20) + 0.5) / 20)
    unequal = {"a": quantiles, "b": quantiles * 10}
    assert analyze_groups(unequal).comparisons.loc[0, "method"] == "welch"
    tiny = analyze_groups({"a": [1], "b": [2]})
    assert tiny.comparisons.loc[0, "method"] == "mannwhitney"
    assert pd.isna(tiny.descriptives.loc[0, "sd"])
    assert analyze_groups({"a": [1, 1], "b": [1, 1]}).comparisons.loc[0, "p_value"] == 1
    undefined = analyze_groups({"a": [1, 1], "b": [1, 1]}, method="student")
    assert pd.isna(undefined.comparisons.loc[0, "p_value"])
    assert undefined.comparisons.loc[0, "stars"] == "NA"


@pytest.mark.parametrize("p, label", [(0.05, "ns"), (0.049, "*"), (0.009, "**"),
                                     (0.0009, "***"), (0.00009, "****"), (np.nan, "NA")])
def test_significance_thresholds(p, label):
    assert significance_label(p) == label


def test_tukey_and_dunnett(groups):
    groups["third"] = [7, 8, 8.5, 10, 11]
    arrays = list(groups.values())
    tukey = analyze_groups(groups, method="anova", posthoc="tukey")
    assert tukey.omnibus.loc[0, "p_value"] == pytest.approx(stats.f_oneway(*arrays).pvalue)
    assert tukey.comparisons.loc[1, "p_value"] == pytest.approx(stats.tukey_hsd(*arrays).pvalue[0, 2])
    dunnett = analyze_groups(groups, method="anova", posthoc="dunnett", control="13")
    expected = stats.dunnett(arrays[0], arrays[2], control=arrays[1], rng=np.random.default_rng(0))
    assert dunnett.comparisons.group_a.tolist() == ["13", "13"]
    assert dunnett.comparisons.p_value.tolist() == pytest.approx(expected.pvalue)


def test_rank_posthoc_and_holm():
    groups = {"a": [1, 2, 3], "b": [2, 3, 4], "c": [5, 6, 7]}
    dunn = analyze_groups(groups, method="kruskal", posthoc="dunn")
    assert dunn.omnibus.loc[0, "p_value"] == pytest.approx(stats.kruskal(*groups.values()).pvalue)
    # Average ranks for a and c are 8/3 and 8. Two ties of size 2.
    variance = 9 * 10 / 12 - 12 / (12 * 8)
    raw = 2 * stats.norm.sf((8 - 8/3) / np.sqrt(variance * (2/3)))
    assert dunn.comparisons.loc[1, "p_raw"] == pytest.approx(raw)
    assert dunn.comparisons.loc[1, "p_value"] == pytest.approx(raw * 3)
    mw = analyze_groups(groups, method="kruskal", posthoc="mannwhitney")
    assert mw.comparisons.loc[0, "p_raw"] == pytest.approx(stats.mannwhitneyu(groups["a"], groups["b"]).pvalue)
    assert (mw.comparisons.p_value >= mw.comparisons.p_raw).all()


def test_parse_wide_and_long(tmp_path):
    path = tmp_path / "column.xlsx"
    pd.DataFrame({"NC": [1, 2], "13": [4, None]}).to_excel(path, index=False)
    wide = read_table(path)
    assert wide.to_dict("list") == {"group": ["NC", "NC", "13"], "value": [1, 2, 4]}
    path = tmp_path / "long.csv"
    path.write_text(" Group ,VALUE\n13,4\nNC,2\nNA,1\n", encoding="utf-8-sig")
    assert read_table(path).group.tolist() == ["13", "NC", "NA"]
    with pytest.raises(ValueError, match="numeric"):
        parse_table(pd.DataFrame({"group": ["NC"], "value": ["bad"]}))
    with pytest.raises(ValueError, match="finite"):
        parse_table(pd.DataFrame({"NC": [np.inf]}), "wide")


def test_auc_and_time_multiplicity(course):
    result = analyze_time_course(course, method="student", auc=True)
    assert result.auc_values.query("group == 'NC' and animal_id == '01'").value.item() == 30
    assert result.auc_values.query("group == '13' and animal_id == '01'").value.item() == 17.5
    assert result.summary.descriptives.n.tolist() == [4] * 6
    row = result.summary.comparisons.iloc[-1]
    assert row.p_value == pytest.approx(min(row.p_within_time * 3, 1))
    assert result.auc_summary.comparisons.loc[0, "method"] == "student"
    with pytest.raises(ValueError, match="complete"):
        analyze_time_course(course.iloc[1:], auc=True)
    with pytest.raises(ValueError, match="Duplicate"):
        analyze_time_course(pd.concat([course, course.iloc[:1]]))


def test_missing_entire_group_at_each_time_remains_descriptive(course):
    data = course[((course.group == "NC") & (course.time == 0)) |
                  ((course.group == "13") & (course.time == 5))]
    summary = analyze_time_course(data).summary
    assert summary.comparisons.empty
    assert summary.omnibus.p_value.isna().all()
    assert summary.omnibus.stars.tolist() == ["NA", "NA"]
    assert summary.descriptives.n.tolist() == [4, 4]


def test_rank_posthoc_with_fully_tied_pair():
    groups = {"a": [1, 1], "b": [1, 1], "c": [2, 3]}
    result = analyze_groups(groups, method="kruskal", posthoc="mannwhitney")
    assert result.comparisons.loc[0, "p_raw"] == 1
    assert result.comparisons.p_value.notna().all()


def test_exports_column_reports(tmp_path, groups):
    data = parse_table(pd.DataFrame(groups))
    write_reports(tmp_path, data, analyze_groups(groups))
    workbook = load_workbook(tmp_path / "prism_ready.xlsx")
    assert list(workbook["Column"].values)[:2] == [("NC", "13"), (1, 2)]
    report = load_workbook(tmp_path / "stats_summary.xlsx")
    assert report.sheetnames == ["Descriptives", "Omnibus", "Comparisons"]
    with (tmp_path / "stats_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        assert {row["table"] for row in csv.DictReader(stream)} == set(report.sheetnames)


def test_export_grouped_replicates_align_by_animal(tmp_path, course):
    data = course.drop(index=0).sample(frac=1, random_state=2)
    write_reports(tmp_path, data, analyze_time_course(data).summary)
    workbook = load_workbook(tmp_path / "prism_ready.xlsx")
    sheet = workbook["Grouped"]
    assert set(cell.value for cell in sheet[1]) >= {"Time", "NC", "13"}
    group_columns = [(cell.column, str(cell.value)) for cell in sheet[1] if cell.value in ("NC", "13")]
    nc_start = next(column for column, name in group_columns if name == "NC")
    result = {sheet.cell(2, col).value: sheet.cell(3, col).value
              for col in range(nc_start, nc_start + 4)}
    assert result == {"01": None, "02": 2, "03": 3, "04": 4}


def test_plot_exports_and_axes(tmp_path, groups, course):
    fig = plot_bar_scatter(groups, tmp_path / "bars", title=r"Reporter$^+$ Cohort",
                           ylabel="Positive area (%)", error="sd", p_format="exact")
    ax = fig.axes[0]
    assert ax.spines["left"].get_visible() and ax.spines["bottom"].get_visible()
    assert not ax.spines["top"].get_visible() and not ax.spines["right"].get_visible()
    assert [obj.get_text() for obj in ax.get_legend().get_texts()] == ["NC(n=5)", "13(n=5)"]
    assert len(ax.patches) == 2
    assert any(item.get_text().startswith("p") for item in ax.texts)
    plot_time_course(course, tmp_path / "time", auc=True, method="student")
    for name in ("bars", "time", "time_auc"):
        svg = (tmp_path / f"{name}.svg").read_text(encoding="utf-8")
        assert "<svg " in svg and "<image " not in svg
        assert (tmp_path / f"{name}.pdf").read_bytes().startswith(b"%PDF-")
        with Image.open(tmp_path / f"{name}.png") as image:
            assert image.info["dpi"] == pytest.approx((600, 600), abs=0.1)
            assert image.width > 600 and image.height > 600



def test_cli_csv_xlsx_and_demo(tmp_path, course):
    path = tmp_path / "groups.csv"
    path.write_text("group,value\nNC,4\nNC,5\n13,6\n13,8\n", encoding="utf-8")
    output = tmp_path / "stats"
    assert main(["-i", str(path), "-o", str(output), "--stats-only"]) == 0
    assert {p.name for p in output.iterdir()} == {
        "stats_summary.xlsx", "stats_summary.csv", "prism_ready.xlsx",
    }
    path = tmp_path / "course.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"ignored": [1]}).to_excel(writer, sheet_name="First", index=False)
        course.to_excel(writer, sheet_name="Time", index=False)
    output = tmp_path / "course"
    assert main(["-i", str(path), "-o", str(output), "--sheet", "Time", "--auc"]) == 0
    assert (output / "time_course_auc.svg").is_file()
    assert "AUC_Column" in load_workbook(output / "prism_ready.xlsx").sheetnames
    assert main(["--demo", "--output", str(tmp_path / "demo")]) == 0
    assert (tmp_path / "demo/bar_scatter/bar_scatter_demo.png").is_file()
    assert (tmp_path / "demo/ipgtt/ipgtt_auc.pdf").is_file()


def test_rejects_duplicate_headers_and_preserves_text_cells(tmp_path):
    path = tmp_path / "duplicate.csv"
    path.write_text("NC,NC\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate column"):
        read_table(path)
    values = {"=NC": [1, 2, 3], "13": [4, 5, 6]}
    write_reports(tmp_path, parse_table(pd.DataFrame(values)), analyze_groups(values))
    header = load_workbook(tmp_path / "prism_ready.xlsx")["Column"]["A1"]
    assert header.value == "=NC" and header.data_type == "s"
