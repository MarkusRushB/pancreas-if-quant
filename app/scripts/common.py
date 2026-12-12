from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tifffile
import yaml
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi


VALID_REGION_MODES = {"nucleus", "expanded_nucleus", "cytoplasm_ring"}
VALID_METRICS = {
    "mean_intensity",
    "median_intensity",
    "max_intensity",
    "integrated_intensity",
    "background_corrected_mean",
    "background_corrected_median",
}


@dataclass
class ImageAnalysis:
    per_cell: list[dict[str, Any]]
    summary: dict[str, Any]
    warnings: list[str]
    dapi: np.ndarray
    marker_images: dict[str, np.ndarray]
    nucleus_labels: np.ndarray
    marker_labels: dict[str, np.ndarray]


def load_config(path: Path) -> dict[str, Any]:
    path = path.resolve()
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    analysis_root = path.parents[1]
    project_root = (analysis_root / str(config["paths"]["project_root"])).resolve()
    config["_config_path"] = path
    config["_analysis_root"] = analysis_root
    config["_project_root"] = project_root
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    reference = str(config["reference_marker"])
    comparisons = [str(value) for value in config.get("comparison_markers", [])]
    markers = config.get("markers", {})
    missing = [name for name in [reference, *comparisons] if name not in markers]
    if missing:
        raise ValueError(f"Markers missing from config: {', '.join(missing)}")
    if not comparisons:
        raise ValueError("comparison_markers must contain at least one marker")
    if float(config["pixel_size_um"]) <= 0:
        raise ValueError("pixel_size_um must be greater than 0")
    for name in [reference, *comparisons]:
        marker = markers[name]
        if marker["region_mode"] not in VALID_REGION_MODES:
            raise ValueError(f"{name}.region_mode is invalid")
        if marker["classification_metric"] not in VALID_METRICS:
            raise ValueError(f"{name}.classification_metric is invalid")
        if float(marker.get("expand_distance_um", 0.0)) < 0:
            raise ValueError(f"{name}.expand_distance_um cannot be negative")


def enabled_markers(config: dict[str, Any]) -> list[str]:
    return [str(config["reference_marker"]), *[str(value) for value in config["comparison_markers"]]]


def markers_for_manifest_row(manifest_row: pd.Series | dict[str, Any], config: dict[str, Any]) -> list[str]:
    active = manifest_row.get("active_markers")
    if isinstance(active, str) and active.strip():
        return [value for value in active.split(";") if value]
    return enabled_markers(config)


def comparison_markers_for_row(manifest_row: pd.Series | dict[str, Any], config: dict[str, Any]) -> list[str]:
    reference = str(config["reference_marker"])
    return [name for name in markers_for_manifest_row(manifest_row, config) if name != reference]


def project_path(config: dict[str, Any], relative: str | Path) -> Path:
    return (Path(config["_project_root"]) / Path(relative)).resolve()


def canonical_image_id(raw_id: str) -> str:
    cleaned = re.sub(r"(?i)\.tiff?$", "", raw_id.strip())
    match = re.fullmatch(r"(?i)(M\d+)[-_]?F?[-_]?(\d{1,3})", cleaned)
    if match:
        sample = match.group(1).upper()
        field = int(match.group(2))
        return f"{sample}-F{field:02d}"
    series = re.fullmatch(r"(?i)(.+)_Series(\d+)_ICC_overlay", cleaned)
    if series:
        return f"{series.group(1)}_Series{int(series.group(2)):03d}"
    return cleaned


def sample_and_field(image_id: str) -> tuple[str, str]:
    match = re.fullmatch(r"(?i)(M\d+)-F(\d+)", image_id)
    if match:
        return match.group(1).upper(), f"F{int(match.group(2)):02d}"
    series = re.fullmatch(r"(?i)(.+)_Series(\d+)", image_id)
    if series:
        return series.group(1), f"Series{int(series.group(2)):03d}"
    return image_id, ""


def _collect_channels(config: dict[str, Any]) -> dict[str, dict[str, list[Path]]]:
    channel_dir = project_path(config, config["paths"]["channel_dir"])
    if not channel_dir.exists():
        raise FileNotFoundError(f"Missing channel directory: {channel_dir}")
    pattern = re.compile(str(config["file_matching"]["channel_regex"]), re.IGNORECASE)
    result: dict[str, dict[str, list[Path]]] = {}
    for path in sorted(channel_dir.iterdir()):
        if not path.is_file():
            continue
        match = pattern.fullmatch(path.name)
        if not match:
            continue
        image_id = canonical_image_id(match.group("raw_id"))
        channel = match.group("channel").lower()
        result.setdefault(image_id, {}).setdefault(channel, []).append(path.resolve())
    return result


def _collect_masks(config: dict[str, Any]) -> dict[str, list[Path]]:
    patterns = [re.compile(str(value), re.IGNORECASE) for value in config["file_matching"]["mask_regexes"]]
    result: dict[str, list[Path]] = {}
    for relative_dir in config["paths"]["mask_dirs"]:
        directory = project_path(config, relative_dir)
        if not directory.exists():
            continue
        for path in sorted(directory.iterdir()):
            if not path.is_file():
                continue
            for pattern in patterns:
                match = pattern.fullmatch(path.name)
                if match:
                    image_id = canonical_image_id(match.group("raw_id"))
                    result.setdefault(image_id, []).append(path.resolve())
                    break
    return result


def _channel_provenance(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    relative = config["paths"].get("channel_provenance_manifest")
    if not relative:
        return {}
    path = project_path(config, relative)
    if not path.exists():
        return {}
    table = pd.read_csv(path)
    if "image_id" not in table.columns:
        raise ValueError(f"Channel provenance has no image_id column: {path}")
    if table["image_id"].duplicated().any():
        raise ValueError(f"Channel provenance contains duplicate image_id values: {path}")
    return {str(row["image_id"]): row.to_dict() for _, row in table.iterrows()}


def _bool_value(value: Any, default: bool) -> bool:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return default
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def read_tiff_2d(path: Path) -> np.ndarray:
    image = tifffile.imread(path)
    if image.ndim != 2:
        raise ValueError(f"Expected 2D TIFF: {path}")
    if not np.issubdtype(image.dtype, np.integer):
        raise ValueError(f"Expected integer TIFF intensity data: {path}")
    return image


def read_label_mask(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        loaded = np.load(path, allow_pickle=True)
        if not isinstance(loaded, np.ndarray) or loaded.shape != ():
            raise ValueError(f"Expected Cellpose _seg.npy dictionary: {path}")
        data = loaded.item()
        if not isinstance(data, dict) or "masks" not in data:
            raise ValueError(f"Cellpose _seg.npy has no masks field: {path}")
        labels = np.asarray(data["masks"])
    else:
        labels = tifffile.imread(path)
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"Expected a 2D integer label mask: {path}")
    if np.any(labels < 0):
        raise ValueError(f"Negative labels are not allowed: {path}")
    return labels.astype(np.int32, copy=False)


def build_manifest(config: dict[str, Any]) -> pd.DataFrame:
    channels = _collect_channels(config)
    masks = _collect_masks(config)
    provenance = _channel_provenance(config)
    markers = enabled_markers(config)
    marker_channels = {name: str(config["markers"][name]["source_channel"]).lower() for name in markers}
    all_ids = sorted(set(channels) | set(masks))
    rows: list[dict[str, Any]] = []
    for image_id in all_ids:
        sample_id, field_id = sample_and_field(image_id)
        channel_group = channels.get(image_id, {})
        mask_candidates = masks.get(image_id, [])
        row: dict[str, Any] = {
            "image_id": image_id,
            "sample_id": sample_id,
            "field_id": field_id,
            "dapi_path": "",
            "mask_path": "",
        }
        errors: list[str] = []

        dapi_candidates = channel_group.get("blue", [])
        if len(dapi_candidates) == 1:
            row["dapi_path"] = str(dapi_candidates[0])
        elif not dapi_candidates:
            errors.append("missing_DAPI")
        else:
            errors.append("duplicate_DAPI")

        if len(mask_candidates) == 1:
            row["mask_path"] = str(mask_candidates[0])
        elif not mask_candidates:
            errors.append("missing_mask")
        else:
            errors.append("duplicate_mask")

        active_markers = [str(config["reference_marker"])]
        for marker in markers:
            column = f"{marker}_path"
            candidates = channel_group.get(marker_channels[marker], [])
            row[column] = str(candidates[0]) if len(candidates) == 1 else ""
            if not candidates:
                if not bool(config["markers"][marker].get("optional_if_channel_missing", False)):
                    errors.append(f"missing_{marker}")
            elif len(candidates) > 1:
                errors.append(f"duplicate_{marker}")
            elif marker not in active_markers:
                active_markers.append(marker)

        reference = str(config["reference_marker"])
        active_comparisons = [name for name in active_markers if name != reference]
        has_white = any(
            str(config["markers"][name]["source_channel"]).lower() == "white" for name in active_comparisons
        )
        row["active_markers"] = ";".join(active_markers)
        row["comparison_markers"] = ";".join(active_comparisons)
        row["experiment_type"] = "red_green_white" if has_white else "red_green"
        provenance_row = provenance.get(image_id, {})
        row["source_kind"] = str(provenance_row.get("source_kind", "independent_channels"))
        row["formal_analysis_allowed"] = _bool_value(provenance_row.get("formal_analysis_allowed"), True)
        pixel_size = provenance_row.get("pixel_size_um", config["pixel_size_um"])
        row["pixel_size_um"] = float(config["pixel_size_um"] if pd.isna(pixel_size) else pixel_size)
        warning = provenance_row.get("quality_warning", "")
        row["quality_warning"] = "" if pd.isna(warning) else str(warning)

        if not errors:
            try:
                shapes = {"DAPI": read_tiff_2d(Path(row["dapi_path"])).shape}
                shapes["mask"] = read_label_mask(Path(row["mask_path"])).shape
                for marker in active_markers:
                    shapes[marker] = read_tiff_2d(Path(row[f"{marker}_path"])).shape
                if len(set(shapes.values())) != 1:
                    errors.append("shape_mismatch: " + ", ".join(f"{key}={value}" for key, value in shapes.items()))
            except Exception as exc:
                errors.append(f"invalid_input: {type(exc).__name__}: {exc}")

        row["status"] = "ready" if not errors else (errors[0] if len(errors) == 1 else "error")
        row["error_message"] = "; ".join(errors)
        rows.append(row)
    columns = [
        "image_id",
        "sample_id",
        "field_id",
        "dapi_path",
        "mask_path",
        *[f"{name}_path" for name in markers],
        "active_markers",
        "comparison_markers",
        "experiment_type",
        "source_kind",
        "formal_analysis_allowed",
        "pixel_size_um",
        "quality_warning",
        "status",
        "error_message",
    ]
    return pd.DataFrame(rows, columns=columns)


def results_dir(config: dict[str, Any]) -> Path:
    return project_path(config, config["paths"]["results_dir"])


def write_manifest(config: dict[str, Any]) -> pd.DataFrame:
    manifest = build_manifest(config)
    output = results_dir(config)
    output.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output / "file_manifest.csv", index=False)
    return manifest


def missing_thresholds(config: dict[str, Any], marker_names: list[str] | None = None) -> list[str]:
    names = marker_names or enabled_markers(config)
    return [name for name in names if config["markers"][name].get("threshold") is None]


def require_confirmed_thresholds(config: dict[str, Any], marker_names: list[str] | None = None) -> None:
    missing = missing_thresholds(config, marker_names)
    if missing:
        names = "/".join(missing)
        raise ValueError(f"{names} threshold尚未确认，请先执行calibration。")


def border_label_ids(labels: np.ndarray) -> set[int]:
    values = set(np.unique(labels[0])) | set(np.unique(labels[-1])) | set(np.unique(labels[:, 0])) | set(
        np.unique(labels[:, -1])
    )
    values.discard(0)
    return {int(value) for value in values}


def remove_labels(labels: np.ndarray, remove_ids: set[int]) -> np.ndarray:
    if not remove_ids:
        return labels.copy()
    result = labels.copy()
    result[np.isin(result, list(remove_ids))] = 0
    return result


def build_region_labels(
    nucleus_labels: np.ndarray,
    marker_config: dict[str, Any],
    pixel_size_um: float,
    expand_distance_override_um: float | None = None,
) -> np.ndarray:
    mode = str(marker_config["region_mode"])
    if mode == "nucleus":
        return nucleus_labels.copy()
    distance_um = (
        float(expand_distance_override_um)
        if expand_distance_override_um is not None
        else float(marker_config.get("expand_distance_um", 0.0))
    )
    distance_pixels = distance_um / float(pixel_size_um)
    expanded = expand_labels_nonoverlap(nucleus_labels, distance_pixels)
    if mode == "expanded_nucleus":
        return expanded
    ring = expanded.copy()
    ring[nucleus_labels > 0] = 0
    return ring


def expand_labels_nonoverlap(labels: np.ndarray, distance_pixels: float) -> np.ndarray:
    if distance_pixels <= 0 or not np.any(labels > 0):
        return labels.copy()
    cell_pixels = labels > 0
    distances, indices = ndi.distance_transform_edt(~cell_pixels, return_indices=True)
    expanded = labels.copy()
    expand_mask = (~cell_pixels) & (distances <= float(distance_pixels))
    nearest = labels[tuple(axis_indices[expand_mask] for axis_indices in indices)]
    expanded[expand_mask] = nearest
    return expanded


def label_boundaries(labels: np.ndarray) -> np.ndarray:
    minimum = ndi.minimum_filter(labels, size=3, mode="nearest")
    maximum = ndi.maximum_filter(labels, size=3, mode="nearest")
    return (labels > 0) & ((minimum != labels) | (maximum != labels))


def _padded_slice(bounds: tuple[slice, slice], shape: tuple[int, int], padding: int) -> tuple[slice, slice]:
    return tuple(
        slice(max(0, bound.start - padding), min(size, bound.stop + padding))
        for bound, size in zip(bounds, shape)
    )  # type: ignore[return-value]


def _median_or_nan(values: np.ndarray) -> float:
    return float(np.median(values)) if values.size else float("nan")


def _local_background(
    image: np.ndarray,
    cell_region: np.ndarray,
    all_regions: np.ndarray,
    inner_pixels: int,
    outer_pixels: int,
    min_pixels: int,
    fallback: float,
) -> float:
    outer = ndi.binary_dilation(cell_region, iterations=max(1, outer_pixels))
    if inner_pixels > 0:
        inner = ndi.binary_dilation(cell_region, iterations=inner_pixels)
        ring = outer & ~inner
    else:
        ring = outer & ~cell_region
    ring &= ~all_regions
    if int(np.count_nonzero(ring)) >= min_pixels:
        return float(np.median(image[ring]))
    return fallback


def _measure_marker(
    image: np.ndarray,
    region_labels: np.ndarray,
    cell_id: int,
    config: dict[str, Any],
    marker_config: dict[str, Any],
    pixel_size_um: float,
    global_background: float,
    bounds: tuple[slice, slice],
) -> dict[str, Any]:
    analysis_config = config["analysis"]
    pixel_size = float(pixel_size_um)
    outer_pixels = max(1, int(math.ceil(float(analysis_config["background_ring_outer_um"]) / pixel_size)))
    inner_pixels = max(0, int(math.ceil(float(analysis_config["background_ring_inner_um"]) / pixel_size)))
    crop = _padded_slice(bounds, region_labels.shape, outer_pixels)
    local_labels = region_labels[crop]
    cell_region = local_labels == cell_id
    values = image[crop][cell_region].astype(np.float64, copy=False)
    area = int(values.size)
    if area:
        mean_value = float(np.mean(values))
        median_value = float(np.median(values))
        max_value = float(np.max(values))
        integrated = float(np.sum(values))
    else:
        mean_value = median_value = max_value = integrated = float("nan")
    background = _local_background(
        image[crop],
        cell_region,
        local_labels > 0,
        inner_pixels,
        outer_pixels,
        int(analysis_config["min_background_pixels"]),
        global_background,
    )
    corrected_mean = mean_value - background
    corrected_median = median_value - background
    threshold = marker_config.get("threshold")
    positive_fraction = (
        float(np.mean((values - background) >= float(threshold))) if threshold is not None and values.size else float("nan")
    )
    return {
        "area_pixels": area,
        "mean_intensity": mean_value,
        "median_intensity": median_value,
        "max_intensity": max_value,
        "integrated_intensity": integrated,
        "local_background": background,
        "background_corrected_mean": corrected_mean,
        "background_corrected_median": corrected_median,
        "positive_pixel_fraction": positive_fraction,
    }


def analyze_manifest_row(
    manifest_row: pd.Series | dict[str, Any],
    config: dict[str, Any],
    allow_null_thresholds: bool = False,
    expand_overrides_um: dict[str, float] | None = None,
) -> ImageAnalysis:
    row = dict(manifest_row)
    if row.get("status") != "ready":
        raise ValueError(f"Image is not ready: {row.get('image_id')}: {row.get('error_message', '')}")
    markers = markers_for_manifest_row(row, config)
    comparisons = comparison_markers_for_row(row, config)
    pixel_size_um = float(row.get("pixel_size_um", config["pixel_size_um"]))
    if not allow_null_thresholds:
        require_confirmed_thresholds(config, markers)

    dapi = read_tiff_2d(Path(row["dapi_path"]))
    raw_labels = read_label_mask(Path(row["mask_path"]))
    marker_images = {name: read_tiff_2d(Path(row[f"{name}_path"])) for name in markers}
    shapes = {dapi.shape, raw_labels.shape, *[image.shape for image in marker_images.values()]}
    if len(shapes) != 1:
        raise ValueError(f"Shape mismatch for {row['image_id']}: {sorted(shapes)}")

    touching_ids = border_label_ids(raw_labels)
    nucleus_labels = (
        remove_labels(raw_labels, touching_ids) if bool(config["analysis"]["exclude_border_cells"]) else raw_labels.copy()
    )
    cell_ids = [int(value) for value in np.unique(nucleus_labels) if value != 0]
    nucleus_boxes = ndi.find_objects(nucleus_labels)
    marker_labels: dict[str, np.ndarray] = {}
    marker_boxes: dict[str, list[tuple[slice, ...] | None]] = {}
    global_backgrounds: dict[str, float] = {}
    for name in markers:
        override = (expand_overrides_um or {}).get(name)
        labels = build_region_labels(nucleus_labels, config["markers"][name], pixel_size_um, override)
        marker_labels[name] = labels
        marker_boxes[name] = ndi.find_objects(labels)
        global_backgrounds[name] = _median_or_nan(marker_images[name][labels == 0])

    per_cell: list[dict[str, Any]] = []
    for cell_id in cell_ids:
        if cell_id > len(nucleus_boxes) or nucleus_boxes[cell_id - 1] is None:
            continue
        nucleus_box = nucleus_boxes[cell_id - 1]
        nucleus_region = nucleus_labels[nucleus_box] == cell_id
        yy, xx = np.nonzero(nucleus_region)
        cell_row: dict[str, Any] = {
            "image_id": row["image_id"],
            "sample_id": row.get("sample_id", ""),
            "field_id": row.get("field_id", ""),
            "experiment_type": row.get("experiment_type", "red_green"),
            "source_kind": row.get("source_kind", "independent_channels"),
            "quality_warning": row.get("quality_warning", ""),
            "pixel_size_um": pixel_size_um,
            "cell_id": cell_id,
            "centroid_x": float(np.mean(xx) + nucleus_box[1].start),
            "centroid_y": float(np.mean(yy) + nucleus_box[0].start),
            "nucleus_area_pixels": int(np.count_nonzero(nucleus_region)),
            "touching_border": cell_id in touching_ids,
        }
        positive_by_marker: dict[str, bool | None] = {}
        for name in markers:
            boxes = marker_boxes[name]
            if cell_id > len(boxes) or boxes[cell_id - 1] is None:
                measurements = {key: float("nan") for key in [
                    "area_pixels", "mean_intensity", "median_intensity", "max_intensity", "integrated_intensity",
                    "local_background", "background_corrected_mean", "background_corrected_median",
                    "positive_pixel_fraction",
                ]}
            else:
                measurements = _measure_marker(
                    marker_images[name],
                    marker_labels[name],
                    cell_id,
                    config,
                    config["markers"][name],
                    pixel_size_um,
                    global_backgrounds[name],
                    boxes[cell_id - 1],
                )
            for metric_name, value in measurements.items():
                cell_row[f"{name}_{metric_name}"] = value
            cell_row[f"{name}_mean"] = measurements["mean_intensity"]
            cell_row[f"{name}_median"] = measurements["median_intensity"]
            cell_row[f"{name}_background"] = measurements["local_background"]
            cell_row[f"{name}_corrected"] = measurements["background_corrected_median"]
            threshold = config["markers"][name].get("threshold")
            if threshold is None:
                positive: bool | None = None
            else:
                metric = str(config["markers"][name]["classification_metric"])
                positive = bool(measurements[metric] >= float(threshold))
            positive_by_marker[name] = positive
            cell_row[f"{name}_positive"] = positive

        reference = str(config["reference_marker"])
        for comparison in comparisons:
            double_value = (
                None
                if positive_by_marker[reference] is None or positive_by_marker[comparison] is None
                else bool(positive_by_marker[reference] and positive_by_marker[comparison])
            )
            cell_row[f"{reference}_{comparison}_double_positive"] = double_value
        if len(comparisons) == 1:
            comparison = comparisons[0]
            cell_row["double_positive"] = cell_row[f"{reference}_{comparison}_double_positive"]
        if positive_by_marker[reference] is not None:
            cell_row["classification"] = " ".join(
                f"{name}{'+' if positive_by_marker[name] else '-'}" for name in markers
            )
        per_cell.append(cell_row)

    warnings_out: list[str] = []
    summary: dict[str, Any] = {
        "image_id": row["image_id"],
        "sample_id": row.get("sample_id", ""),
        "field_id": row.get("field_id", ""),
        "experiment_type": row.get("experiment_type", "red_green"),
        "source_kind": row.get("source_kind", "independent_channels"),
        "quality_warning": row.get("quality_warning", ""),
        "pixel_size_um": pixel_size_um,
        "total_DAPI_cells": len(per_cell),
    }
    for name in markers:
        values = [item[f"{name}_positive"] for item in per_cell]
        summary[f"{name}_positive_cells"] = int(sum(value is True for value in values)) if all(
            value is not None for value in values
        ) else float("nan")
    reference = str(config["reference_marker"])
    for comparison in comparisons:
        double_key = f"{reference}_{comparison}_double_positive"
        double_values = [item[double_key] for item in per_cell]
        double_count = int(sum(value is True for value in double_values)) if all(
            value is not None for value in double_values
        ) else float("nan")
        summary[f"{reference}_{comparison}_double_positive_cells"] = double_count
        denominator = summary[f"{reference}_positive_cells"]
        percent_key = f"{reference}_{comparison}_double_positive_percent_of_{reference}"
        if isinstance(denominator, float) and math.isnan(denominator):
            summary[percent_key] = float("nan")
        elif denominator == 0:
            summary[percent_key] = float("nan")
            warnings_out.append(f"{row['image_id']}: {reference}_positive_cells is 0; {percent_key} set to NaN")
        else:
            summary[percent_key] = float(double_count) / float(denominator) * 100.0

    return ImageAnalysis(per_cell, summary, warnings_out, dapi, marker_images, nucleus_labels, marker_labels)


def scale_for_display(image: np.ndarray) -> np.ndarray:
    values = image.astype(np.float64, copy=False)
    low, high = np.percentile(values, [0.5, 99.5])
    if high <= low:
        low, high = float(values.min()), float(values.max())
    if high <= low:
        return np.zeros(values.shape, dtype=np.uint8)
    return np.clip((values - low) / (high - low) * 255.0, 0, 255).astype(np.uint8)


def _font(size: int) -> ImageFont.ImageFont:
    for candidate in ["arial.ttf", "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def make_qc_image(
    analysis: ImageAnalysis,
    config: dict[str, Any],
    output_path: Path,
    calibration_mode: bool = False,
    expand_overrides_um: dict[str, float] | None = None,
) -> None:
    markers = list(analysis.marker_images)
    rgb = np.zeros((*analysis.dapi.shape, 3), dtype=np.uint8)
    rgb[..., 2] = scale_for_display(analysis.dapi)
    for name in markers:
        scaled = scale_for_display(analysis.marker_images[name])
        color = np.asarray(config["markers"][name].get("display_color", [255, 255, 255]), dtype=np.uint16)
        scaled_16 = scaled.astype(np.uint16)
        for channel_index in range(3):
            rgb[..., channel_index] = np.maximum(
                rgb[..., channel_index], ((scaled_16 * color[channel_index]) // 255).astype(np.uint8)
            )

    nucleus_boundary = label_boundaries(analysis.nucleus_labels)
    rgb[nucleus_boundary] = (0, 180, 255)
    for name in markers:
        boundary = label_boundaries(analysis.marker_labels[name])
        rgb[boundary] = tuple(int(value) for value in config["markers"][name].get("display_color", [255, 255, 255]))

    reference = str(config["reference_marker"])
    comparisons = [name for name in markers if name != reference]
    rows_by_id = {int(row["cell_id"]): row for row in analysis.per_cell}
    if not calibration_mode and rows_by_id:
        max_label = int(analysis.nucleus_labels.max())
        colors = np.zeros((max_label + 1, 3), dtype=np.uint8)
        for cell_id, row in rows_by_id.items():
            ref = bool(row[f"{reference}_positive"])
            positive_comparisons = [name for name in comparisons if bool(row.get(f"{name}_positive"))]
            if ref and len(positive_comparisons) >= 2:
                colors[cell_id] = (255, 255, 255)
            elif ref and positive_comparisons:
                first = positive_comparisons[0]
                colors[cell_id] = (
                    (255, 215, 0)
                    if str(config["markers"][first]["source_channel"]).lower() == "green"
                    else (255, 80, 200)
                )
            elif ref:
                colors[cell_id] = (255, 60, 60)
            elif len(positive_comparisons) == 1:
                colors[cell_id] = tuple(
                    int(value) for value in config["markers"][positive_comparisons[0]]["display_color"]
                )
            elif positive_comparisons:
                colors[cell_id] = (80, 255, 255)
            else:
                colors[cell_id] = (0, 180, 255)
        boundary_ids = analysis.nucleus_labels[nucleus_boundary]
        rgb[nucleus_boundary] = colors[boundary_ids]

    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    font = _font(12)
    max_labels = int(config["analysis"].get("qc_max_cell_labels", 250))
    rows = analysis.per_cell
    if calibration_mode:
        step = max(1, math.ceil(len(rows) / max_labels)) if rows else 1
        rows_to_label = rows[::step]
    else:
        rows_to_label = [row for row in rows if any(row.get(f"{name}_positive") for name in markers)]
    for row in rows_to_label:
        draw.text((float(row["centroid_x"]), float(row["centroid_y"])), str(row["cell_id"]), fill="white", font=font)

    legend_lines = [f"DAPI cells: {len(rows)}", "cyan: DAPI nucleus"]
    for name in markers:
        marker = config["markers"][name]
        distance = (expand_overrides_um or {}).get(name, marker.get("expand_distance_um", 0.0))
        legend_lines.append(f"{name}: {marker['region_mode']}, expand={float(distance):g} um")
        legend_lines.append(f"{name} threshold: {marker.get('threshold')}")
    if not calibration_mode:
        legend_lines.append("boundary: red=reference; yellow=red+green; magenta=red+white; white=triple")
    line_height = 17
    legend_width = 420
    draw.rectangle((6, 6, legend_width, 14 + len(legend_lines) * line_height), fill=(0, 0, 0))
    for index, line in enumerate(legend_lines):
        draw.text((12, 10 + index * line_height), line, fill="white", font=font)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def sample_summary(per_image: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    if per_image.empty:
        return pd.DataFrame()
    reference = str(config["reference_marker"])
    rows: list[dict[str, Any]] = []
    group_columns = ["sample_id"] + (["experiment_type"] if "experiment_type" in per_image.columns else [])
    for group_key, group in per_image.groupby(group_columns, dropna=False):
        keys = group_key if isinstance(group_key, tuple) else (group_key,)
        sample_id = keys[0]
        row: dict[str, Any] = {
            "sample_id": sample_id,
            "field_count": int(len(group)),
            "sample_total_DAPI_cells": int(group["total_DAPI_cells"].sum()),
            f"sample_total_{reference}_positive_cells": int(group[f"{reference}_positive_cells"].sum()),
        }
        if len(keys) > 1:
            row["experiment_type"] = keys[1]
        for comparison in config["comparison_markers"]:
            comparison = str(comparison)
            double_col = f"{reference}_{comparison}_double_positive_cells"
            if double_col not in group.columns:
                continue
            valid = group[double_col].notna()
            if not bool(valid.any()):
                continue
            total_double = int(group.loc[valid, double_col].sum())
            denominator = int(group.loc[valid, f"{reference}_positive_cells"].sum())
            row[f"sample_total_{reference}_{comparison}_double_positive_cells"] = total_double
            row[f"sample_{reference}_{comparison}_double_positive_percent_of_{reference}"] = (
                total_double / denominator * 100.0 if denominator else float("nan")
            )
        rows.append(row)
    return pd.DataFrame(rows)
