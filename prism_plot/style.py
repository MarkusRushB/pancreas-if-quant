"""Shared GraphPad-style rendering settings."""

from itertools import cycle
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import fontManager

COLORS = ("#FF3B30", "#3355FF", "#008457", "#9C46A0", "#D37D02", "#008A9A")
MARKERS = ("s", "o", "^", "D", "v", "P", "X", "h")


def group_styles(groups):
    return dict(zip(groups, zip(cycle(COLORS), cycle(MARKERS))))


def prism_style():
    china = ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
             "PingFang SC", "SimHei", "SimSun")
    installed = {font.name for font in fontManager.ttflist}
    family = ["Arial", "DejaVu Sans"] if "Arial" in installed else ["DejaVu Sans"]
    chinese_font = next((font for font in china if font in installed), None)
    if chinese_font:
        family.append(chinese_font)
    return mpl.rc_context({
        "font.family": family,
        "font.size": 9,
        "mathtext.fontset": "dejavusans",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "black",
        "axes.linewidth": 0.9,
        "axes.grid": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.top": False,
        "ytick.right": False,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "legend.frameon": False,
        "svg.fonttype": "path",
        "pdf.fonttype": 42,
        "savefig.dpi": 600,
        "savefig.facecolor": "white",
        "savefig.transparent": False,
    })


def new_axes(*, compact=False, time_course=False):
    if compact:
        # The reference panel is approximately 82 by 145 px inside the chart.
        figure = Figure(figsize=(3.2, 2.7))
        axes = figure.add_axes((0.27, 0.22, 0.33, 0.69))
        axes.tick_params(labelsize=8, length=4, pad=2)
    elif time_course:
        figure = Figure(figsize=(6.1, 3.3))
        axes = figure.add_axes((0.12, 0.17, 0.72, 0.73))
    else:
        figure = Figure(figsize=(4.3, 3.4))
        axes = figure.add_axes((0.16, 0.16, 0.60, 0.73))
    FigureCanvasAgg(figure)
    return figure, axes


def save_figure(figure, stem):
    """Save vectors plus a 600 DPI white-background PNG."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("svg", "pdf", "png"):
        figure.savefig(stem.parent / f"{stem.name}.{extension}", format=extension,
                       dpi=600, bbox_inches="tight", pad_inches=0.06)
