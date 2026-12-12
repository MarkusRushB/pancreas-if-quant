from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import pandas as pd

try:
    from .common import (
        analyze_manifest_row,
        load_config,
        make_qc_image,
        markers_for_manifest_row,
        project_path,
        require_confirmed_thresholds,
        results_dir,
        sample_summary,
        write_manifest,
    )
except ImportError:
    from common import (
        analyze_manifest_row,
        load_config,
        make_qc_image,
        markers_for_manifest_row,
        project_path,
        require_confirmed_thresholds,
        results_dir,
        sample_summary,
        write_manifest,
    )


def run(
    config_path: Path,
    image_ids: list[str] | None = None,
    max_images: int | None = None,
    allow_derived_rgb: bool = False,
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
        raise ValueError("No ready images selected for analysis")
    if not (allow_derived_rgb or bool(config["analysis"].get("allow_derived_rgb_channels", False))):
        blocked = selected[~selected["formal_analysis_allowed"].astype(bool)]
        if not blocked.empty:
            ids = ", ".join(blocked["image_id"].astype(str).tolist())
            raise ValueError(
                f"以下图像来自扁平RGB启发式拆分，默认禁止正式分析: {ids}。"
                "请优先提供独立原始通道；仅作探索时可加 --allow-derived-rgb。"
            )
    required_markers = list(
        dict.fromkeys(name for _, row in selected.iterrows() for name in markers_for_manifest_row(row, config))
    )
    require_confirmed_thresholds(config, required_markers)

    output = results_dir(config)
    qc_dir = output / "qc"
    per_cell: list[dict] = []
    per_image: list[dict] = []
    log_rows: list[dict] = []
    for _, row in selected.iterrows():
        image_id = str(row["image_id"])
        try:
            result = analyze_manifest_row(row, config)
            per_cell.extend(result.per_cell)
            per_image.append(result.summary)
            make_qc_image(result, config, qc_dir / f"{image_id}_qc.png")
            for message in result.warnings:
                warnings.warn(message)
                log_rows.append({"image_id": image_id, "level": "warning", "message": message})
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            warnings.warn(f"{image_id}: {message}")
            log_rows.append({"image_id": image_id, "level": "error", "message": message})

    per_cell_df = pd.DataFrame(per_cell)
    per_image_df = pd.DataFrame(per_image)
    output.mkdir(parents=True, exist_ok=True)
    log_df = pd.DataFrame(log_rows, columns=["image_id", "level", "message"])
    log_df.to_csv(output / "analysis_log.csv", index=False)
    log_dir = project_path(config, config["paths"]["logs_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    log_df.to_csv(log_dir / "analysis_log.csv", index=False)
    if per_image_df.empty:
        raise RuntimeError("All selected images failed; inspect results/analysis_log.csv")
    per_sample_df = sample_summary(per_image_df, config)
    per_cell_df.to_csv(output / "per_cell.csv", index=False)
    per_image_df.to_csv(output / "per_image_summary.csv", index=False)
    per_sample_df.to_csv(output / "per_sample_summary.csv", index=False)
    print(f"Processed {len(per_image_df)} image(s), {len(per_cell_df)} cell(s).")
    print(f"Results: {output}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run formal DAPI-gated marker co-expression analysis.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--image-id", action="append", dest="image_ids")
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--allow-derived-rgb", action="store_true")
    parser.add_argument("--experiment-type", choices=["red_green", "red_green_white"])
    args = parser.parse_args()
    analysis_root = Path(__file__).resolve().parents[1]
    try:
        return run(
            analysis_root / args.config,
            args.image_ids,
            args.max_images,
            args.allow_derived_rgb,
            args.experiment_type,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
