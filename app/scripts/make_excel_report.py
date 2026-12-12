#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把一次运行的 CSV 结果变成一张能看懂的 Excel。

用法：
    python make_excel_report.py --run "./ui_runs/fluorescence_batch_20261027_173002"
    python make_excel_report.py --run <task_dir> --open

产物：
    <task_dir>\结果汇总_<时间>.xlsx
        - 一页看懂：每个样本一行，关键的细胞数 / 阳性数 / 共表达百分比 + 一句人话
        - 逐视野：每个视野的明细
        - 逐细胞：所有细胞的强度（数据多，放在最后）
        - 参数与来源：阈值、像素尺寸、本次运行的设置
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

# 把 app/vendor 加进搜索路径：openpyxl 不装进 conda 环境，跟着工具走
_VENDOR = Path(__file__).resolve().parents[1] / "vendor"
if str(_VENDOR) not in sys.path:
    sys.path.insert(0, str(_VENDOR))

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.chart import BarChart, Reference

HEADER_FILL = PatternFill("solid", fgColor="1F3864")
HEADER_FONT = Font(color="FFFFFF", bold=True, size=11)
TITLE_FONT = Font(bold=True, size=16, color="1F3864")
BIG_FONT = Font(bold=True, size=22, color="1F3864")
NOTE_FONT = Font(size=10, color="7F7F7F")
THIN = Side(style="thin", color="D9D9D9")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def find_csv(task_dir: Path, name: str) -> Path | None:
    for p in [task_dir / "results" / name, task_dir / name]:
        if p.exists():
            return p
    return None


def read_csv(path: Path | None) -> pd.DataFrame:
    if path is None or not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig")


def pct(v) -> str:
    try:
        return f"{float(v):.1f}%"
    except (TypeError, ValueError):
        return ""


def style_header(ws, ncols: int, row: int = 1) -> None:
    for c in range(1, ncols + 1):
        cell = ws.cell(row=row, column=c)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDER
    ws.row_dimensions[row].height = 30


def autosize(ws, df: pd.DataFrame, max_width: int = 42, min_width: int = 9) -> None:
    for idx, col in enumerate(df.columns, start=1):
        width = max(min_width, min(max_width, int(df[col].astype(str).str.len().max() if len(df) else 12) + 4))
        ws.column_dimensions[get_column_letter(idx)].width = width


def write_table(ws, df: pd.DataFrame, start_row: int = 1, number_formats: dict | None = None) -> int:
    """把 DataFrame 写成表，返回最后一行的行号。"""
    number_formats = number_formats or {}
    if df.empty:
        ws.cell(row=start_row, column=1, value="（没有数据）").font = NOTE_FONT
        return start_row
    for j, col in enumerate(df.columns, start=1):
        ws.cell(row=start_row, column=j, value=str(col))
    style_header(ws, len(df.columns), start_row)
    for i, (_, row) in enumerate(df.iterrows(), start=start_row + 1):
        for j, col in enumerate(df.columns, start=1):
            v = row[col]
            if pd.isna(v):
                v = ""
            elif isinstance(v, (bool,)):
                v = "是" if v else "否"
            cell = ws.cell(row=i, column=j, value=v)
            cell.border = BORDER
            if col in number_formats:
                cell.number_format = number_formats[col]
    return start_row + len(df)




def _as_bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "yes"])


def augment_image(image: pd.DataFrame, cell: pd.DataFrame) -> pd.DataFrame:
    """补上三通道共阳（RFP∩INS·SST∩GCG），分母是 RFP 阳性细胞。"""
    if image.empty:
        return image
    df = image.copy()
    if not cell.empty and {"RFP_positive", "INS_SST_positive", "GCG_positive"} <= set(cell.columns):
        triple = _as_bool(cell["RFP_positive"]) & _as_bool(cell["INS_SST_positive"]) & _as_bool(cell["GCG_positive"])
        by_image = triple.groupby(cell["image_id"]).sum()
        df["RFP_INS_SST_GCG_triple_positive_cells"] = df["image_id"].map(by_image).fillna(0).astype(int)
        rfp = pd.to_numeric(df["RFP_positive_cells"], errors="coerce")
        df["RFP_INS_SST_GCG_triple_positive_percent_of_RFP"] = (
            df["RFP_INS_SST_GCG_triple_positive_cells"] / rfp.replace(0, pd.NA) * 100
        ).round(3)
    return df


def pooled_from_images(image: pd.DataFrame) -> pd.DataFrame:
    """用逐视野数据合并算样本级总数（比 per_sample_summary 多一组三通道）。"""
    if image.empty:
        return pd.DataFrame()
    rows = []
    for sample_id, g in image.groupby("sample_id"):
        def total(col):
            return int(pd.to_numeric(g[col], errors="coerce").fillna(0).sum()) if col in g.columns else 0
        dapi = total("total_DAPI_cells")
        rfp = total("RFP_positive_cells")
        ins = total("RFP_INS_SST_double_positive_cells")
        gcg = total("RFP_GCG_double_positive_cells")
        tri = total("RFP_INS_SST_GCG_triple_positive_cells")
        rows.append({
            "sample_id": sample_id,
            "field_count": len(g),
            "sample_total_DAPI_cells": dapi,
            "sample_total_RFP_positive_cells": rfp,
            "sample_total_RFP_INS_SST_double_positive_cells": ins,
            "sample_RFP_INS_SST_double_positive_percent_of_RFP": (ins / rfp * 100) if rfp else 0,
            "sample_total_RFP_GCG_double_positive_cells": gcg,
            "sample_RFP_GCG_double_positive_percent_of_RFP": (gcg / rfp * 100) if rfp else 0,
            "sample_total_RFP_INS_SST_GCG_triple_positive_cells": tri,
            "sample_RFP_INS_SST_GCG_triple_positive_percent_of_RFP": (tri / rfp * 100) if rfp else 0,
        })
    return pd.DataFrame(rows)

def field_stats(image: pd.DataFrame) -> pd.DataFrame:
    """按样本汇总：把每个视野当成一次重复，算均值±标准差和范围。"""
    if image.empty:
        return pd.DataFrame()
    df = image.copy()
    for src, dst in [
        ("RFP_INS_SST_double_positive_percent_of_RFP", "_pct_ins"),
        ("RFP_GCG_double_positive_percent_of_RFP", "_pct_gcg"),
        ("RFP_INS_SST_GCG_triple_positive_percent_of_RFP", "_pct_tri"),
    ]:
        if src in df.columns:
            df[dst] = pd.to_numeric(df[src], errors="coerce")
    out = []
    for sample_id, g in df.groupby("sample_id"):
        def stat(col):
            if col not in g.columns:
                return "", ""
            v = pd.to_numeric(g[col], errors="coerce").dropna()
            if v.empty:
                return "", ""
            return f"{v.mean():.1f} ± {v.std(ddof=1) if len(v) > 1 else 0:.1f}", f"{v.min():.0f} – {v.max():.0f}"
        dapi_mean, dapi_range = stat("total_DAPI_cells")
        ins_mean, ins_range = stat("_pct_ins")
        gcg_mean, gcg_range = stat("_pct_gcg")
        rfp_mean, rfp_range = stat("RFP_positive_cells")
        tri_mean, tri_range = stat("_pct_tri")
        out.append({
            "样本": sample_id,
            "视野数": len(g),
            "DAPI 细胞/视野（均值±SD）": dapi_mean,
            "RFP 阳性/视野（均值±SD）": rfp_mean,
            "RFP∩INS·SST 占 RFP（均值±SD）": ins_mean,
            "INS·SST 视野范围": ins_range,
            "RFP∩GCG 占 RFP（均值±SD）": gcg_mean,
            "GCG 视野范围": gcg_range,
            "三通道共阳 占 RFP（均值±SD）": tri_mean,
            "三通道 视野范围": tri_range,
        })
    return pd.DataFrame(out)


def qc_flags(image: pd.DataFrame) -> pd.DataFrame:
    """给每个视野打一个能看懂的质量提示（不删数据，只标黄）。"""
    if image.empty:
        return image
    df = image.copy()
    notes = []
    for _, r in df.iterrows():
        n_rfp = pd.to_numeric(pd.Series([r.get("RFP_positive_cells")]), errors="coerce").iloc[0]
        n_dapi = pd.to_numeric(pd.Series([r.get("total_DAPI_cells")]), errors="coerce").iloc[0]
        msg = []
        if pd.notna(n_rfp) and n_rfp < 10:
            msg.append(f"RFP 阳性只有 {int(n_rfp)} 个，可能没染上/拍偏")
        if pd.notna(n_dapi) and n_dapi < 300:
            msg.append(f"细胞数偏少（{int(n_dapi)}）")
        if pd.notna(n_rfp) and pd.notna(n_dapi) and n_dapi > 0 and n_rfp / n_dapi < 0.01:
            msg.append("RFP 阳性率低于 1%")
        notes.append("；".join(msg))
    df.insert(len(df.columns), "视野质量提示", notes)
    return df


def add_field_chart(wb, image: pd.DataFrame) -> None:
    """每视野的 INS·SST / GCG 百分比柱状图。"""
    if image.empty:
        return
    ws = wb.create_sheet("视野图")
    ws["A1"] = "每个视野的共表达百分比"
    ws["A1"].font = Font(bold=True, size=13, color="1F3864")
    header = ["视野", "RFP∩INS·SST 占 RFP (%)", "RFP∩GCG 占 RFP (%)", "三通道共阳 占 RFP (%)"]
    for j, h in enumerate(header, start=1):
        ws.cell(row=3, column=j, value=h)
    style_header(ws, len(header), 3)
    ws.row_dimensions[3].height = 42
    ws.column_dimensions["A"].width = 16
    ws.column_dimensions["B"].width = 24
    ws.column_dimensions["C"].width = 24
    ws.column_dimensions["D"].width = 24
    for i, (_, r) in enumerate(image.iterrows(), start=4):
        ws.cell(row=i, column=1, value=str(r.get("field_id") or r.get("image_id")))
        for j, col in enumerate([
            "RFP_INS_SST_double_positive_percent_of_RFP",
            "RFP_GCG_double_positive_percent_of_RFP",
            "RFP_INS_SST_GCG_triple_positive_percent_of_RFP",
        ], start=2):
            v = pd.to_numeric(pd.Series([r.get(col)]), errors="coerce").iloc[0]
            c = ws.cell(row=i, column=j, value=None if pd.isna(v) else float(v))
            c.number_format = "0.0"
    last = 3 + len(image)
    chart = BarChart()
    chart.type = "col"
    chart.style = 10
    chart.title = "每视野共表达百分比（分母 = RFP 阳性细胞）"
    chart.y_axis.title = "% of RFP+ cells"
    chart.y_axis.scaling.min = 0
    chart.x_axis.title = "视野"
    data = Reference(ws, min_col=2, max_col=4, min_row=3, max_row=last)
    cats = Reference(ws, min_col=1, min_row=4, max_row=last)
    chart.add_data(data, titles_from_data=True)
    chart.set_categories(cats)
    chart.height = 10
    chart.width = 22
    ws.add_chart(chart, "E4")
    ws.column_dimensions["A"].width = 14

def latest_run(root: Path) -> Path | None:
    if not root.exists():
        return None
    runs = [p for p in root.iterdir() if p.is_dir() and p.name.startswith("fluorescence_batch_")]
    if not runs:
        return None
    return max(runs, key=lambda p: p.stat().st_mtime)


def build(task_dir: Path, open_after: bool = False) -> Path:
    sample = read_csv(find_csv(task_dir, "per_sample_summary.csv"))
    image = read_csv(find_csv(task_dir, "per_image_summary.csv"))
    cell = read_csv(find_csv(task_dir, "per_cell.csv"))
    image = augment_image(image, cell)
    pooled = pooled_from_images(image)
    if not pooled.empty:
        sample = pooled
    log = read_csv(find_csv(task_dir, "analysis_log.csv"))

    record = {}
    rec_path = task_dir / "provenance" / "run_record.json"
    if rec_path.exists():
        try:
            record = json.loads(rec_path.read_text(encoding="utf-8"))
        except Exception:
            record = {}

    settings = record.get("settings", {}) or {}
    task_dir_name = task_dir.name
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    wb = Workbook()

    # ── Sheet 1：一页看懂 ────────────────────────────────
    ws = wb.active
    ws.title = "一页看懂"
    ws["A1"] = "四色荧光共染统计 · 结果汇总"
    ws["A1"].font = TITLE_FONT
    ws["A2"] = f"运行：{task_dir_name}        生成：{now}"
    ws["A2"].font = NOTE_FONT
    ws["A3"] = f"输出目录：{task_dir}"
    ws["A3"].font = NOTE_FONT

    row = 5
    if sample.empty:
        ws.cell(row=row, column=1, value="没有 per_sample_summary.csv，无法汇总。").font = NOTE_FONT
    else:
        for _, s in sample.iterrows():
            ws.cell(row=row, column=1, value=f"样本 {s.get('sample_id', '')}").font = Font(bold=True, size=13, color="1F3864")
            row += 1
            big = [
                ("视野数", s.get("field_count", "")),
                ("细胞总数（DAPI）", s.get("sample_total_DAPI_cells", "")),
                ("RFP 阳性细胞", s.get("sample_total_RFP_positive_cells", "")),
                ("RFP∩INS·SST 双阳", s.get("sample_total_RFP_INS_SST_double_positive_cells", "")),
                ("占 RFP 阳性", pct(s.get("sample_RFP_INS_SST_double_positive_percent_of_RFP"))),
                ("RFP∩GCG 双阳", s.get("sample_total_RFP_GCG_double_positive_cells", "")),
                ("占 RFP 阳性", pct(s.get("sample_RFP_GCG_double_positive_percent_of_RFP"))),
                ("三通道共阳", s.get("sample_total_RFP_INS_SST_GCG_triple_positive_cells", "")),
                ("占 RFP 阳性", pct(s.get("sample_RFP_INS_SST_GCG_triple_positive_percent_of_RFP"))),
            ]
            col = 1
            for label, value in big:
                ws.cell(row=row, column=col, value=label).font = NOTE_FONT
                c = ws.cell(row=row + 1, column=col, value=value)
                c.font = BIG_FONT
                c.alignment = Alignment(horizontal="center")
                col += 1
            row += 3

            ins_pct = s.get("sample_RFP_INS_SST_double_positive_percent_of_RFP")
            gcg_pct = s.get("sample_RFP_GCG_double_positive_percent_of_RFP")
            sentence = (
                f"{s.get('sample_total_RFP_positive_cells', 0)} 个 RFP 阳性细胞里，"
                f"{s.get('sample_total_RFP_INS_SST_double_positive_cells', 0)} 个同时表达 INS·SST（{pct(ins_pct)}），"
                f"{s.get('sample_total_RFP_GCG_double_positive_cells', 0)} 个同时表达 GCG（{pct(gcg_pct)}），"
                f"{s.get('sample_total_RFP_INS_SST_GCG_triple_positive_cells', 0)} 个三种都表达（{pct(s.get('sample_RFP_INS_SST_GCG_triple_positive_percent_of_RFP'))}）。"
            )
            ws.cell(row=row, column=1, value="一句话：").font = Font(bold=True)
            ws.cell(row=row, column=2, value=sentence)
            ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=9)
            ws.cell(row=row, column=2).alignment = Alignment(wrap_text=True, vertical="center")
            ws.row_dimensions[row].height = 34
            row += 2

        ws.cell(row=row, column=1, value="⚠ 阈值口径").font = Font(bold=True, color="C00000")
        row += 1
        ws.cell(row=row, column=1,
                value="当前 RFP=260 / INS·SST=140 / GCG=460 是人工比对参考值，不是用阴性或单染对照组确认的正式阈值。"
                      "若要做组间比较，建议先补对照组，或至少在论文里注明这一口径。")
        ws.cell(row=row, column=1).alignment = Alignment(wrap_text=True)
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=7)
        ws.row_dimensions[row].height = 42
        for c in range(1, 8):
            ws.column_dimensions[get_column_letter(c)].width = 16

    # 视野间波动：把每个视野当一次重复
    fs = field_stats(image)
    if not fs.empty:
        row += 3
        ws.cell(row=row, column=1, value="视野间波动（把每个视野当一次重复）").font = Font(bold=True, size=12, color="1F3864")
        row += 1
        start = row
        last = write_table(ws, fs, start)
        for c in range(1, len(fs.columns) + 1):
            ws.column_dimensions[get_column_letter(c)].width = max(14, ws.column_dimensions[get_column_letter(c)].width or 0)
        row = last + 2
        ws.cell(row=row, column=1,
                value="说明：上面「一页看懂」里的百分比是按总数合并算的（pooled）；这张表是把每个视野各算一个百分比再求均值±SD，"
                      "更能看出视野之间的波动。两种口径都常用，写论文时注明用的是哪种就行。")
        ws.cell(row=row, column=1).font = NOTE_FONT
        ws.cell(row=row, column=1).alignment = Alignment(wrap_text=True)
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=8)
        ws.row_dimensions[row].height = 40

    # ── Sheet 2：逐视野 ─────────────────────────────────
    ws2 = wb.create_sheet("逐视野")
    if image.empty:
        ws2["A1"] = "没有 per_image_summary.csv"
    else:
        fmt = {
            "pixel_size_um": "0.000000",
            "RFP_INS_SST_double_positive_percent_of_RFP": "0.0",
            "RFP_GCG_double_positive_percent_of_RFP": "0.0",
        }
        image_qc = qc_flags(image)
        last = write_table(ws2, image_qc, 1, fmt)
        note_col = list(image_qc.columns).index("视野质量提示") + 1
        warn_fill = PatternFill("solid", fgColor="FFF2CC")
        for i in range(2, last + 1):
            if ws2.cell(row=i, column=note_col).value:
                for c in range(1, len(image_qc.columns) + 1):
                    ws2.cell(row=i, column=c).fill = warn_fill
        ws2.freeze_panes = "A2"
        ws2.auto_filter.ref = f"A1:{get_column_letter(len(image_qc.columns))}{last}"
        autosize(ws2, image_qc)

    add_field_chart(wb, image)

    # ── Sheet 3：逐细胞 ─────────────────────────────────
    ws3 = wb.create_sheet("逐细胞")
    if cell.empty:
        ws3["A1"] = "没有 per_cell.csv"
    else:
        last = write_table(ws3, cell, 1)
        ws3.freeze_panes = "A2"
        autosize(ws3, cell, max_width=24)

    # ── Sheet 4：参数与来源 ─────────────────────────────
    ws4 = wb.create_sheet("参数与来源")
    info = [
        ("运行目录", str(task_dir)),
        ("开始时间", record.get("started_at", "")),
        ("结束时间", record.get("completed_at", "")),
        ("状态", record.get("status", "")),
        ("像素尺寸 (µm/px)", settings.get("pixel_size_um", "")),
        ("阈值（参考通道 RFP）", 260),
        ("阈值（INS·SST）", 140),
        ("阈值（GCG）", 460),
        ("细胞核外扩（µm）", "3"),
        ("统计口径", "DAPI 定核 → 外扩 3 µm → 各 marker 背景校正后取中位数 → 与阈值比较"),
        ("Python", (record.get("environment", {}) or {}).get("python", "")),
    ]
    ws4["A1"] = "参数与来源"
    ws4["A1"].font = TITLE_FONT
    r = 3
    for k, v in info:
        ws4.cell(row=r, column=1, value=k).font = Font(bold=True)
        ws4.cell(row=r, column=2, value=str(v)).alignment = Alignment(wrap_text=True)
        r += 1
    ws4.column_dimensions["A"].width = 24
    ws4.column_dimensions["B"].width = 90

    # ── Sheet 5：日志 ───────────────────────────────────
    ws5 = wb.create_sheet("运行日志")
    if log.empty:
        ws5["A1"] = "没有警告或错误。"
    else:
        last = write_table(ws5, log, 1)
        autosize(ws5, log)

    out = task_dir / f"结果汇总_{datetime.now().strftime('%H%M%S')}.xlsx"
    wb.save(out)
    print(f"已生成：{out}")

    # 再放一份到工具的「统计结果」文件夹，省得每次翻 runs 目录
    try:
        easy_dir = Path(__file__).resolve().parents[2] / "统计结果"
        easy_dir.mkdir(parents=True, exist_ok=True)
        easy = easy_dir / f"{task_dir_name}_汇总.xlsx"
        import shutil
        shutil.copyfile(out, easy)
        print(f"好找的一份：{easy}")
    except Exception as exc:  # noqa: BLE001
        print(f"（拷贝到「统计结果」失败：{exc}）")
    if open_after:
        os.startfile(str(out))  # noqa: S606 - 只有 Windows 用
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="把荧光统计的 CSV 变成一份看得懂的 Excel")
    ap.add_argument("--run", help="运行目录（fluorescence_batch_...）；不给就用最新的")
    ap.add_argument("--root", help="去哪找最新的运行目录，默认工具目录下的 ui_runs")
    ap.add_argument("--open", action="store_true", help="生成后直接打开")
    args = ap.parse_args()

    if args.run:
        task_dir = Path(args.run).expanduser().resolve()
    else:
        roots = []
        if args.root:
            roots.append(Path(args.root))
        roots += [Path.cwd() / "ui_runs", Path.cwd() / "validation_runs",
                  Path(__file__).resolve().parents[2] / "ui_runs",
                  Path(__file__).resolve().parents[2] / "validation_runs"]
        task_dir = None
        for root in roots:
            task_dir = latest_run(root)
            if task_dir:
                break
        if task_dir is None:
            print("找不到运行目录，请用 --run 指定。")
            return 1

    if not task_dir.exists():
        print(f"目录不存在：{task_dir}")
        return 1
    build(task_dir, open_after=args.open)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
