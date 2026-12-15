"""Read tidy measurements and write statistical and Prism exchange workbooks."""

from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

COLUMN_FIELDS = ("group", "value")
TIME_FIELDS = ("animal_id", "group", "time", "value")


def _blank(value):
    return pd.isna(value) or isinstance(value, str) and not value.strip()


def _text(value):
    # Excel may store a numeric group or replicate identifier.
    if isinstance(value, (float, np.floating)) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _numeric(series, field):
    if series.map(_blank).any():
        raise ValueError(f"Missing {field} in a populated row")
    try:
        numbers = pd.to_numeric(series, errors="raise").astype(float)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{field} must be numeric: {exc}") from exc
    if not np.isfinite(numbers).all():
        raise ValueError(f"{field} must be finite")
    return numbers


def parse_table(frame, layout="auto"):
    """Normalize a DataFrame to group/value or animal_id/group/time/value."""
    frame = frame.copy()
    if layout not in ("auto", "long", "wide", "time"):
        raise ValueError(f"Unknown layout: {layout}")
    if any(_blank(value) for value in frame.columns):
        raise ValueError("Every input column needs a header")
    headers = [_text(value) for value in frame.columns]
    lower = [value.lower() for value in headers]
    if len(set(lower)) != len(lower):
        raise ValueError("Duplicate column headers")
    frame.columns = headers
    if layout == "auto":
        if set(COLUMN_FIELDS).issubset(lower):
            layout = "time" if "time" in lower else "long"
        else:
            layout = "wide"

    if layout == "wide":
        records = [(name, value) for name in headers for value in frame[name]
                   if not _blank(value)]
        if empty_groups := [name for name in headers if frame[name].map(_blank).all()]:
            raise ValueError(f"Wide table has empty groups: {', '.join(empty_groups)}")
        frame = pd.DataFrame(records, columns=COLUMN_FIELDS)
    else:
        fields = TIME_FIELDS if layout == "time" else COLUMN_FIELDS
        if missing := set(fields).difference(lower):
            raise ValueError(f"Missing columns for {layout} layout: {', '.join(sorted(missing))}")
        frame.columns = lower
        frame = frame.loc[:, list(fields)]
        frame = frame.loc[~frame.apply(lambda col: col.map(_blank)).all(axis=1)]
    if frame.empty:
        raise ValueError("Input contains no measurements")

    id_fields = ("group", "animal_id") if layout == "time" else ("group",)
    for field in id_fields:
        if frame[field].map(_blank).any():
            raise ValueError(f"Missing {field} in a populated row")
        frame[field] = frame[field].map(_text)
    frame["value"] = _numeric(frame.value, "value")
    if layout == "time":
        frame["time"] = _numeric(frame.time, "time")
        if frame.duplicated(subset=["group", "animal_id", "time"]).any():
            raise ValueError("Duplicate measurement for the same group, animal_id and time")
    return frame.reset_index(drop=True)


def read_table(path, *, layout="auto", sheet=0):
    """Read a UTF-8 CSV or an XLSX worksheet without coercing textual animal IDs."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path, header=None, dtype=str, keep_default_na=False,
                            encoding="utf-8-sig")
    elif path.suffix.lower() == ".xlsx":
        try:
            frame = pd.read_excel(path, sheet_name=sheet, header=None, dtype=object,
                                  keep_default_na=False)
        except BadZipFile as exc:
            raise ValueError(f"Invalid XLSX workbook: {path}") from exc
    else:
        raise ValueError("Input file must end in .csv or .xlsx")
    if frame.empty:
        raise ValueError("Input contains no measurements")
    frame.columns = frame.iloc[0].tolist()
    return parse_table(frame.iloc[1:], layout)


def _write_row(sheet, row, values):
    for column, value in enumerate(values, start=1):
        if pd.isna(value):
            value = None
        elif isinstance(value, np.generic):
            value = value.item()
        cell = sheet.cell(row=row, column=column, value=value)
        if isinstance(value, str):
            cell.data_type = "s"


def _finish_sheet(sheet, header_rows=1):
    sheet.freeze_panes = f"A{header_rows + 1}"
    for row in sheet.iter_rows(max_row=header_rows):
        for cell in row:
            cell.font = Font(bold=True)
    for cells in sheet.columns:
        width = max((len(str(cell.value)) for cell in cells if cell.value is not None),
                    default=0)
        sheet.column_dimensions[get_column_letter(cells[0].column)].width = min(65, max(10, width + 2))


def _write_workbook(path, tables, *, grouped=None):
    workbook = Workbook()
    workbook.remove(workbook.active)
    for name, table in tables.items():
        sheet = workbook.create_sheet(name)
        _write_row(sheet, 1, table.columns)
        for index, row in enumerate(table.itertuples(index=False, name=None), start=2):
            _write_row(sheet, index, row)
        _finish_sheet(sheet)
    if grouped is not None:
        sheet = workbook.create_sheet("Grouped", 0)
        for index, row in enumerate(grouped, start=1):
            _write_row(sheet, index, row)
        _finish_sheet(sheet, header_rows=2)
    workbook.save(path)


def _column(data):
    return pd.DataFrame({group: rows.value.reset_index(drop=True)
                         for group, rows in data.groupby("group", sort=False)})


def _grouped(data):
    group_header, animal_header = ["Time"], ["animal_id"]
    times = np.sort(data.time.unique())
    blocks = []
    for name, rows in data.groupby("group", sort=False):
        animals = rows.animal_id.unique()
        group_header.extend([name, *([None] * (len(animals) - 1))])
        animal_header.extend(animals)
        matrix = rows.pivot(index="time", columns="animal_id", values="value")
        blocks.append(matrix.reindex(index=times, columns=animals))
    values = pd.concat(blocks, axis=1).itertuples(index=False, name=None)
    return [group_header, animal_header, *[(t, *row) for t, row in zip(times, values)]]


def write_reports(directory, data, summary, *, auc_values=None, auc_summary=None):
    """Export full statistics and paste-ready Column or Grouped values."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tables = dict(Descriptives=summary.descriptives, Omnibus=summary.omnibus,
                  Comparisons=summary.comparisons)
    prism_tables = {}
    grouped = None
    if "time" in data.columns:
        grouped = _grouped(data)
        prism_tables["Long"] = data.loc[:, list(TIME_FIELDS)]
    else:
        prism_tables["Column"] = _column(data)
    if auc_summary is not None:
        tables.update(AUC_Values=auc_values, AUC_Descriptives=auc_summary.descriptives,
                      AUC_Omnibus=auc_summary.omnibus, AUC_Comparisons=auc_summary.comparisons)
        prism_tables["AUC_Column"] = _column(auc_values)
    _write_workbook(directory / "stats_summary.xlsx", tables)
    csv_tables = [table.assign(table=name) for name, table in tables.items()]
    pd.concat(csv_tables, ignore_index=True).to_csv(
        directory / "stats_summary.csv", index=False, encoding="utf-8-sig")
    _write_workbook(directory / "prism_ready.xlsx", prism_tables, grouped=grouped)
