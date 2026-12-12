from __future__ import annotations

import argparse
import filecmp
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

try:
    from .common import canonical_image_id, load_config, project_path
except ImportError:
    from common import canonical_image_id, load_config, project_path


QUALITY_WARNING = (
    "white/红/绿/DAPI由扁平RGB overlay按共同分量启发式拆分；四个原始荧光通道不可从三个RGB分量唯一恢复，"
    "不得替代显微镜导出的独立单通道原始数据。"
)


def decompose_rgbw(rgb: np.ndarray) -> dict[str, np.ndarray]:
    if rgb.ndim != 3 or rgb.shape[2] != 3 or not np.issubdtype(rgb.dtype, np.integer):
        raise ValueError("Expected an integer RGB TIFF with shape (Y, X, 3)")
    common = np.min(rgb, axis=2)
    working = rgb.astype(np.int64, copy=False)
    shared = common.astype(np.int64, copy=False)
    return {
        "red": (working[..., 0] - shared).astype(rgb.dtype),
        "green": (working[..., 1] - shared).astype(rgb.dtype),
        "blue": (working[..., 2] - shared).astype(rgb.dtype),
        "white": common.astype(rgb.dtype, copy=False),
    }


def scale_bar_pixel_size_um(rgb: np.ndarray, scale_bar_um: float) -> float:
    maximum = float(np.iinfo(rgb.dtype).max)
    white = np.all(rgb >= maximum * 0.94, axis=2)
    white[: int(rgb.shape[0] * 0.75)] = False
    longest = 0
    for row in white:
        indices = np.flatnonzero(row)
        if not indices.size:
            continue
        breaks = np.where(np.diff(indices) > 1)[0]
        starts = np.r_[0, breaks + 1]
        ends = np.r_[breaks, indices.size - 1]
        longest = max(longest, int(np.max(indices[ends] - indices[starts] + 1)))
    if longest < rgb.shape[1] * 0.05:
        raise ValueError("Could not identify the horizontal scale bar in the lower image area")
    return float(scale_bar_um) / float(longest)


def _write_without_overwrite(path: Path, image: np.ndarray) -> str:
    if path.exists():
        existing = tifffile.imread(path)
        if existing.shape != image.shape or existing.dtype != image.dtype or not np.array_equal(existing, image):
            raise FileExistsError(f"Existing derived channel differs; refusing to overwrite: {path}")
        return "existing"
    tifffile.imwrite(path, image)
    return "written"


def run(config_path: Path, apply: bool) -> int:
    config = load_config(config_path)
    source_dir = project_path(config, config["paths"]["rgbw_overlay_dir"])
    original_dir = project_path(config, config["paths"]["original_dir"])
    channel_dir = project_path(config, config["paths"]["channel_dir"])
    provenance_path = project_path(config, config["paths"]["channel_provenance_manifest"])
    scale_bar_um = float(config["import_rgbw"]["scale_bar_um"])
    sources = sorted([*source_dir.glob("*.tif"), *source_dir.glob("*.tiff")])
    if not sources:
        raise ValueError(f"No TIFF files found: {source_dir}")
    if apply:
        original_dir.mkdir(parents=True, exist_ok=True)
        channel_dir.mkdir(parents=True, exist_ok=True)
        provenance_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for source in sources:
        rgb = tifffile.imread(source)
        channels = decompose_rgbw(rgb)
        pixel_size_um = scale_bar_pixel_size_um(rgb, scale_bar_um)
        image_id = canonical_image_id(source.stem)
        copied = original_dir / source.name
        if apply:
            if copied.exists() and not filecmp.cmp(source, copied, shallow=False):
                raise FileExistsError(f"Existing original differs; refusing to overwrite: {copied}")
            if not copied.exists():
                shutil.copy2(source, copied)
            statuses = {
                color: _write_without_overwrite(channel_dir / f"{source.name} ({color}).tif", image)
                for color, image in channels.items()
            }
        else:
            statuses = {color: "planned" for color in channels}
        rows.append(
            {
                "image_id": image_id,
                "source_path": str(source.resolve()),
                "copied_original_path": str(copied.resolve()),
                "source_kind": "flattened_rgb_heuristic",
                "decomposition": "white=min(R,G,B); color=RGB-white",
                "pixel_size_um": pixel_size_um,
                "pixel_size_source": f"embedded_{scale_bar_um:g}um_scale_bar",
                "formal_analysis_allowed": False,
                "quality_warning": QUALITY_WARNING,
                **{f"{color}_status": status for color, status in statuses.items()},
            }
        )
    table = pd.DataFrame(rows)
    if apply:
        table.to_csv(provenance_path, index=False)
        print(f"Imported {len(table)} RGBW overlay(s). Provenance: {provenance_path}")
    else:
        print(table[["image_id", "source_kind"]].to_string(index=False))
        print("Dry run only; use --apply to copy originals and write derived channels.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Import flattened red/green/white+DAPI RGB overlays with provenance.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    analysis_root = Path(__file__).resolve().parents[1]
    try:
        return run(analysis_root / args.config, args.apply)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
