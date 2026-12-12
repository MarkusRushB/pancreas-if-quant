import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

from scripts.common import (
    analyze_manifest_row,
    build_manifest,
    build_region_labels,
    require_confirmed_thresholds,
    sample_summary,
)
from scripts.import_rgbw_overlays import decompose_rgbw, scale_bar_pixel_size_um


CHANNEL_REGEX = r"^(?P<raw_id>.+)\.tif \((?P<channel>blue|red|green|white)\)\.tif$"


def make_config(root: Path, dtype_threshold=50, ins_mode="nucleus"):
    return {
        "_project_root": root,
        "paths": {
            "channel_dir": "channels",
            "mask_dirs": ["masks"],
            "results_dir": "results",
            "logs_dir": "logs",
            "model_path": "model",
        },
        "file_matching": {
            "channel_regex": CHANNEL_REGEX,
            "mask_regexes": [r"^(?P<raw_id>.+)\.tif \(blue\)_seg\.npy$"],
        },
        "pixel_size_um": 1.0,
        "reference_marker": "NGN3",
        "comparison_markers": ["INS"],
        "markers": {
            "NGN3": {
                "role": "reference",
                "source_channel": "red",
                "display_color": [255, 0, 0],
                "region_mode": "nucleus",
                "expand_distance_um": 0.0,
                "classification_metric": "background_corrected_median",
                "threshold": dtype_threshold,
            },
            "INS": {
                "role": "comparison",
                "source_channel": "green",
                "display_color": [0, 255, 0],
                "region_mode": ins_mode,
                "expand_distance_um": 2.0,
                "classification_metric": "background_corrected_median",
                "threshold": dtype_threshold,
            },
        },
        "analysis": {
            "exclude_border_cells": False,
            "background_ring_inner_um": 0.0,
            "background_ring_outer_um": 1.0,
            "min_background_pixels": 1,
            "qc_max_cell_labels": 50,
        },
        "calibration": {"expand_distances_um": [2.0, 3.0, 4.0], "percentiles": [50, 99]},
    }


def write_image_set(root: Path, mask, red, green, dapi=None, raw_id="M01_F01", white=None):
    channels = root / "channels"
    masks = root / "masks"
    channels.mkdir(parents=True, exist_ok=True)
    masks.mkdir(parents=True, exist_ok=True)
    dapi = np.zeros_like(red) if dapi is None else dapi
    paths = {}
    for color, image in [("blue", dapi), ("red", red), ("green", green)]:
        path = channels / f"{raw_id}.tif ({color}).tif"
        tifffile.imwrite(path, image)
        paths[color] = path
    if white is not None:
        path = channels / f"{raw_id}.tif (white).tif"
        tifffile.imwrite(path, white)
        paths["white"] = path
    mask_path = masks / f"{raw_id}.tif (blue)_seg.npy"
    np.save(mask_path, {"masks": mask})
    return {
        "image_id": "M01-F01",
        "sample_id": "M01",
        "field_id": "F01",
        "dapi_path": str(paths["blue"]),
        "mask_path": str(mask_path),
        "NGN3_path": str(paths["red"]),
        "INS_path": str(paths["green"]),
        "status": "ready",
        "error_message": "",
        **({"GCG_path": str(paths["white"])} if white is not None else {}),
    }


def base_arrays(dtype=np.uint8):
    mask = np.zeros((9, 9), np.uint16)
    mask[4, 4] = 1
    red = np.full((9, 9), 10, dtype)
    green = np.full((9, 9), 10, dtype)
    return mask, red, green


def test_label_zero_is_not_a_cell(tmp_path):
    mask, red, green = base_arrays()
    mask[:] = 0
    red[4, 4] = 255
    green[4, 4] = 255
    result = analyze_manifest_row(write_image_set(tmp_path, mask, red, green), make_config(tmp_path))
    assert result.per_cell == []
    assert result.summary["total_DAPI_cells"] == 0


def test_each_nonzero_label_is_one_cell_id(tmp_path):
    mask, red, green = base_arrays()
    mask[2, 2] = 1
    mask[6, 6] = 5
    result = analyze_manifest_row(write_image_set(tmp_path, mask, red, green), make_config(tmp_path))
    assert {row["cell_id"] for row in result.per_cell} == {1, 5}


def test_red_signal_outside_dapi_does_not_make_positive_cell(tmp_path):
    mask, red, green = base_arrays()
    red[0, 0] = 255
    result = analyze_manifest_row(write_image_set(tmp_path, mask, red, green), make_config(tmp_path))
    assert result.per_cell[0]["NGN3_positive"] is False


def test_green_signal_outside_cell_region_does_not_make_positive_cell(tmp_path):
    mask, red, green = base_arrays()
    green[0, 0] = 255
    config = make_config(tmp_path, ins_mode="expanded_nucleus")
    result = analyze_manifest_row(write_image_set(tmp_path, mask, red, green), config)
    assert result.per_cell[0]["INS_positive"] is False


def test_expanded_labels_do_not_overlap():
    labels = np.zeros((7, 9), np.int32)
    labels[3, 2] = 1
    labels[3, 6] = 2
    marker = {"region_mode": "expanded_nucleus", "expand_distance_um": 4.0}
    expanded = build_region_labels(labels, marker, pixel_size_um=1.0)
    assert set(np.unique(expanded)) <= {0, 1, 2}
    assert expanded[3, 2] == 1
    assert expanded[3, 6] == 2
    assert expanded[3, 4] in {1, 2}


def test_red_cell_a_green_cell_b_is_not_double_positive(tmp_path):
    mask = np.zeros((9, 9), np.uint16)
    mask[3, 3] = 1
    mask[5, 5] = 2
    red = np.zeros((9, 9), np.uint8)
    green = np.zeros((9, 9), np.uint8)
    red[3, 3] = 100
    green[5, 5] = 100
    result = analyze_manifest_row(write_image_set(tmp_path, mask, red, green), make_config(tmp_path))
    assert sum(row["double_positive"] for row in result.per_cell) == 0


def test_same_cell_red_green_is_double_positive(tmp_path):
    mask, red, green = base_arrays()
    red[4, 4] = 100
    green[4, 4] = 100
    result = analyze_manifest_row(write_image_set(tmp_path, mask, red, green), make_config(tmp_path))
    assert result.per_cell[0]["double_positive"] is True


def test_double_positive_percent_formula(tmp_path):
    mask = np.zeros((9, 9), np.uint16)
    mask[2, 2] = 1
    mask[6, 6] = 2
    red = np.zeros((9, 9), np.uint8)
    green = np.zeros((9, 9), np.uint8)
    red[2, 2] = red[6, 6] = 100
    green[2, 2] = 100
    result = analyze_manifest_row(write_image_set(tmp_path, mask, red, green), make_config(tmp_path))
    assert result.summary["NGN3_positive_cells"] == 2
    assert result.summary["NGN3_INS_double_positive_cells"] == 1
    assert result.summary["NGN3_INS_double_positive_percent_of_NGN3"] == 50.0


def test_zero_reference_positive_returns_nan(tmp_path):
    mask, red, green = base_arrays()
    green[4, 4] = 100
    result = analyze_manifest_row(write_image_set(tmp_path, mask, red, green), make_config(tmp_path))
    assert math.isnan(result.summary["NGN3_INS_double_positive_percent_of_NGN3"])
    assert result.warnings


@pytest.mark.parametrize("dtype,value,threshold", [(np.uint8, 100, 50), (np.uint16, 1000, 500)])
def test_8bit_and_16bit_intensity_is_preserved(tmp_path, dtype, value, threshold):
    mask, red, green = base_arrays(dtype)
    red[4, 4] = value
    green[4, 4] = value
    result = analyze_manifest_row(
        write_image_set(tmp_path, mask, red, green), make_config(tmp_path, dtype_threshold=threshold)
    )
    assert result.per_cell[0]["NGN3_mean_intensity"] == value
    assert result.per_cell[0]["INS_mean_intensity"] == value


def test_missing_mask_is_reported(tmp_path):
    config = make_config(tmp_path)
    channels = tmp_path / "channels"
    channels.mkdir()
    for color in ["blue", "red", "green"]:
        tifffile.imwrite(channels / f"M01_F01.tif ({color}).tif", np.zeros((5, 5), np.uint8))
    manifest = build_manifest(config)
    assert manifest.iloc[0]["status"] == "missing_mask"
    assert "missing_mask" in manifest.iloc[0]["error_message"]


def test_shape_mismatch_is_reported(tmp_path):
    mask = np.zeros((5, 5), np.uint16)
    red = np.zeros((5, 5), np.uint8)
    green = np.zeros((6, 5), np.uint8)
    write_image_set(tmp_path, mask, red, green)
    manifest = build_manifest(make_config(tmp_path))
    assert "shape_mismatch" in manifest.iloc[0]["error_message"]


def test_current_two_marker_config_does_not_require_white(tmp_path):
    mask, red, green = base_arrays()
    write_image_set(tmp_path, mask, red, green)
    manifest = build_manifest(make_config(tmp_path))
    assert manifest.iloc[0]["status"] == "ready"
    assert "GCG_path" not in manifest.columns


def test_future_third_marker_is_supported(tmp_path):
    mask, red, green = base_arrays()
    white = np.full((9, 9), 10, np.uint8)
    red[4, 4] = green[4, 4] = white[4, 4] = 100
    config = make_config(tmp_path)
    config["comparison_markers"] = ["INS", "GCG"]
    config["markers"]["GCG"] = {
        "role": "comparison",
        "source_channel": "white",
        "display_color": [255, 255, 255],
        "region_mode": "nucleus",
        "expand_distance_um": 0.0,
        "classification_metric": "background_corrected_median",
        "threshold": 50,
    }
    write_image_set(tmp_path, mask, red, green, white=white)
    manifest = build_manifest(config)
    result = analyze_manifest_row(manifest.iloc[0], config)
    assert result.per_cell[0]["NGN3_GCG_double_positive"] is True
    assert result.summary["NGN3_GCG_double_positive_cells"] == 1


def test_mixed_two_and_three_target_images_are_supported(tmp_path):
    mask, red, green = base_arrays()
    white = np.full((9, 9), 10, np.uint8)
    red[4, 4] = green[4, 4] = white[4, 4] = 100
    config = make_config(tmp_path)
    config["comparison_markers"] = ["INS", "WHITE"]
    config["markers"]["WHITE"] = {
        "role": "comparison",
        "source_channel": "white",
        "display_color": [255, 255, 255],
        "region_mode": "nucleus",
        "expand_distance_um": 0.0,
        "classification_metric": "background_corrected_median",
        "threshold": 50,
        "optional_if_channel_missing": True,
    }
    write_image_set(tmp_path, mask, red, green, raw_id="M01_F01")
    write_image_set(tmp_path, mask, red, green, raw_id="M02_F01", white=white)
    manifest = build_manifest(config)
    two_marker = manifest.loc[manifest["image_id"] == "M01-F01"].iloc[0]
    three_marker = manifest.loc[manifest["image_id"] == "M02-F01"].iloc[0]
    assert two_marker["status"] == "ready"
    assert two_marker["experiment_type"] == "red_green"
    assert three_marker["status"] == "ready"
    assert three_marker["experiment_type"] == "red_green_white"
    result = analyze_manifest_row(three_marker, config)
    assert result.summary["NGN3_INS_double_positive_cells"] == 1
    assert result.summary["NGN3_WHITE_double_positive_cells"] == 1


def test_flat_rgb_decomposition_tracks_common_white_component():
    rgb = np.array([[[100, 60, 20], [80, 80, 80]]], dtype=np.uint8)
    channels = decompose_rgbw(rgb)
    assert channels["white"].tolist() == [[20, 80]]
    assert channels["red"].tolist() == [[80, 0]]
    assert channels["green"].tolist() == [[40, 0]]
    assert channels["blue"].tolist() == [[0, 0]]


def test_scale_bar_pixel_size_is_detected_from_bottom_line():
    rgb = np.zeros((100, 120, 3), dtype=np.uint8)
    rgb[95, 70:110] = 255
    assert scale_bar_pixel_size_um(rgb, 100.0) == 2.5


def test_null_threshold_blocks_formal_analysis(tmp_path):
    config = make_config(tmp_path)
    config["markers"]["NGN3"]["threshold"] = None
    with pytest.raises(ValueError, match="calibration"):
        require_confirmed_thresholds(config)


def test_sample_summary_uses_pooled_counts_not_mean_percent(tmp_path):
    config = make_config(tmp_path)
    per_image = pd.DataFrame(
        [
            {
                "sample_id": "M01",
                "total_DAPI_cells": 10,
                "NGN3_positive_cells": 1,
                "NGN3_INS_double_positive_cells": 1,
                "NGN3_INS_double_positive_percent_of_NGN3": 100.0,
            },
            {
                "sample_id": "M01",
                "total_DAPI_cells": 10,
                "NGN3_positive_cells": 9,
                "NGN3_INS_double_positive_cells": 0,
                "NGN3_INS_double_positive_percent_of_NGN3": 0.0,
            },
        ]
    )
    summary = sample_summary(per_image, config).iloc[0]
    assert summary["sample_total_NGN3_positive_cells"] == 10
    assert summary["sample_NGN3_INS_double_positive_percent_of_NGN3"] == 10.0
