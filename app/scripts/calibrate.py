from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from .common import (
        analyze_manifest_row,
        enabled_markers,
        load_config,
        make_qc_image,
        project_path,
        results_dir,
        write_manifest,
    )
except ImportError:
    from common import (
        analyze_manifest_row,
        enabled_markers,
        load_config,
        make_qc_image,
        project_path,
        results_dir,
        write_manifest,
    )


def _histogram(values: np.ndarray, marker: str, distance_um: float, output: Path) -> None:
    finite = values[np.isfinite(values)]
    figure, axis = plt.subplots(figsize=(7, 4.5))
    axis.hist(finite, bins=80, color="#376092", alpha=0.85)
    axis.set_title(f"{marker} background-corrected median; expand={distance_um:g} um")
    axis.set_xlabel("background_corrected_median")
    axis.set_ylabel("cell count")
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def run(
    config_path: Path,
    image_ids: list[str] | None = None,
    max_images: int | None = None,
    experiment_type: str | None = None,
) -> int:
    config = load_config(config_path)
    manifest = write_manifest(config)
    selected = manifest[manifest["status"] == "ready"]
    if image_ids:
        selected = selected[selected["image_id"].isin(image_ids)]
    if experiment_type:
        selected = selected[selected["experiment_type"] == experiment_type]
    if max_images is not None:
        selected = selected.head(max_images)
    if selected.empty:
        raise ValueError("No ready images selected for calibration")

    output = results_dir(config) / "calibration"
    if experiment_type:
        output = output / experiment_type
    output.mkdir(parents=True, exist_ok=True)
    calibration_markers = enabled_markers(config)
    distances = [float(value) for value in config["calibration"]["expand_distances_um"]]
    percentile_values = [float(value) for value in config["calibration"]["percentiles"]]
    all_cells: list[dict] = []
    long_values: list[dict] = []
    log_rows: list[dict] = []

    for distance_um in distances:
        overrides = {name: distance_um for name in calibration_markers}
        distance_label = f"expand_{distance_um:g}um"
        for _, manifest_row in selected.iterrows():
            image_id = str(manifest_row["image_id"])
            try:
                result = analyze_manifest_row(
                    manifest_row,
                    config,
                    allow_null_thresholds=True,
                    expand_overrides_um=overrides,
                )
                for row in result.per_cell:
                    row = dict(row)
                    row["calibration_expand_distance_um"] = distance_um
                    all_cells.append(row)
                    for marker in result.marker_images:
                        long_values.append(
                            {
                                "image_id": row["image_id"],
                                "sample_id": row["sample_id"],
                                "cell_id": row["cell_id"],
                                "marker": marker,
                                "expand_distance_um": distance_um,
                                "background_corrected_median": row[f"{marker}_background_corrected_median"],
                            }
                        )
                make_qc_image(
                    result,
                    config,
                    output / "qc" / distance_label / f"{image_id}_qc.png",
                    calibration_mode=True,
                    expand_overrides_um=overrides,
                )
            except Exception as exc:
                log_rows.append(
                    {"image_id": image_id, "expand_distance_um": distance_um, "message": f"{type(exc).__name__}: {exc}"}
                )

    per_cell_df = pd.DataFrame(all_cells)
    values_df = pd.DataFrame(long_values)
    per_cell_df.to_csv(output / "per_cell_metrics.csv", index=False)
    values_df.to_csv(output / "marker_intensity_values.csv", index=False)
    log_df = pd.DataFrame(log_rows, columns=["image_id", "expand_distance_um", "message"])
    log_df.to_csv(output / "calibration_log.csv", index=False)
    log_dir = project_path(config, config["paths"]["logs_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    log_df.to_csv(log_dir / "calibration_log.csv", index=False)
    percentile_rows: list[dict] = []
    for (marker, distance_um), group in values_df.groupby(["marker", "expand_distance_um"]):
        values = group["background_corrected_median"].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        row = {"marker": marker, "expand_distance_um": distance_um, "cell_count": int(finite.size)}
        for percentile in percentile_values:
            row[f"p{percentile:g}"] = float(np.percentile(finite, percentile)) if finite.size else float("nan")
        percentile_rows.append(row)
        _histogram(finite, str(marker), float(distance_um), output / f"{marker}_{distance_um:g}um_histogram.png")
    pd.DataFrame(percentile_rows).to_csv(output / "intensity_percentiles.csv", index=False)

    negative_manifest_value = config["calibration"].get("negative_control_manifest")
    if negative_manifest_value:
        negative_manifest_path = project_path(config, negative_manifest_value)
        negative_manifest = pd.read_csv(negative_manifest_path)
        negative_manifest = negative_manifest[negative_manifest["status"] == "ready"]
        negative_values: list[dict] = []
        for distance_um in distances:
            overrides = {name: distance_um for name in calibration_markers}
            for _, manifest_row in negative_manifest.iterrows():
                result = analyze_manifest_row(
                    manifest_row,
                    config,
                    allow_null_thresholds=True,
                    expand_overrides_um=overrides,
                )
                for row in result.per_cell:
                    active_markers = [name for name in enabled_markers(config) if f"{name}_background_corrected_median" in row]
                    for marker in active_markers:
                        negative_values.append(
                            {
                                "image_id": row["image_id"],
                                "cell_id": row["cell_id"],
                                "marker": marker,
                                "expand_distance_um": distance_um,
                                "background_corrected_median": row[f"{marker}_background_corrected_median"],
                            }
                        )
        negative_df = pd.DataFrame(negative_values)
        negative_df.to_csv(output / "negative_control_intensity_values.csv", index=False)
        candidate_rows: list[dict] = []
        for (marker, distance_um), group in negative_df.groupby(["marker", "expand_distance_um"]):
            values = group["background_corrected_median"].to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            candidate_rows.append(
                {
                    "marker": marker,
                    "expand_distance_um": distance_um,
                    **{
                        f"candidate_p{percentile:g}": float(np.percentile(finite, percentile)) if finite.size else float("nan")
                        for percentile in [95.0, 97.5, 99.0, 99.5]
                    },
                }
            )
        pd.DataFrame(candidate_rows).to_csv(output / "negative_control_candidate_thresholds.csv", index=False)
    (output / "README.txt").write_text(
        "这些分布、百分位和直方图只是候选统计信息，不是正式阳性阈值。\n"
        "请结合阴性对照、单染对照和QC图人工确认expand_distance_um及各marker threshold。\n",
        encoding="utf-8",
    )
    print(f"Calibration images: {len(selected)}; distances: {distances}")
    print(f"Calibration output: {output}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate expansion-distance QC and marker intensity distributions.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--image-id", action="append", dest="image_ids")
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--experiment-type", choices=["red_green", "red_green_white"])
    args = parser.parse_args()
    analysis_root = Path(__file__).resolve().parents[1]
    try:
        return run(analysis_root / args.config, args.image_ids, args.max_images, args.experiment_type)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
