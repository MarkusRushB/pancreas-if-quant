from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .common import border_label_ids, load_config, read_label_mask, read_tiff_2d, results_dir, write_manifest
except ImportError:
    from common import border_label_ids, load_config, read_label_mask, read_tiff_2d, results_dir, write_manifest


def run(config_path: Path) -> int:
    config = load_config(config_path)
    manifest = write_manifest(config)
    rows: list[dict[str, object]] = []
    for _, item in manifest.iterrows():
        if not str(item.get("mask_path", "")):
            continue
        labels = read_label_mask(Path(item["mask_path"]))
        dapi = read_tiff_2d(Path(item["dapi_path"]))
        ids = np.unique(labels)
        ids = ids[ids > 0]
        areas = np.bincount(labels.ravel())[ids] if ids.size else np.array([], dtype=int)
        pixel_size = float(item["pixel_size_um"])
        shape_ok = labels.shape == dapi.shape
        rows.append(
            {
                "image_id": item["image_id"],
                "experiment_type": item["experiment_type"],
                "source_kind": item["source_kind"],
                "height": labels.shape[0],
                "width": labels.shape[1],
                "pixel_size_um": pixel_size,
                "shape_matches_DAPI": shape_ok,
                "label_count": int(ids.size),
                "border_label_count": len(border_label_ids(labels)),
                "cell_density_per_mpx": float(ids.size) / float(labels.size) * 1_000_000.0,
                "median_nucleus_area_px": float(np.median(areas)) if areas.size else float("nan"),
                "median_nucleus_area_um2": float(np.median(areas)) * pixel_size**2 if areas.size else float("nan"),
                "p05_nucleus_area_px": float(np.percentile(areas, 5)) if areas.size else float("nan"),
                "p95_nucleus_area_px": float(np.percentile(areas, 95)) if areas.size else float("nan"),
                "mask_valid": bool(shape_ok and ids.size > 0),
            }
        )
    table = pd.DataFrame(rows)
    table["density_review_flag"] = False
    for _, indices in table.groupby(["experiment_type", "height", "width"]).groups.items():
        values = table.loc[indices, "cell_density_per_mpx"]
        if len(values) < 4:
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 3.0 * iqr, q3 + 3.0 * iqr
        table.loc[indices, "density_review_flag"] = (values < low) | (values > high)
    output = results_dir(config) / "mask_qc_summary.csv"
    table.to_csv(output, index=False)
    print(
        table.groupby(["experiment_type", "height", "width"])
        .agg(
            images=("image_id", "count"),
            min_labels=("label_count", "min"),
            median_labels=("label_count", "median"),
            max_labels=("label_count", "max"),
            invalid_masks=("mask_valid", lambda values: int((~values).sum())),
            density_flags=("density_review_flag", "sum"),
        )
        .to_string()
    )
    print(f"Mask QC: {output}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate DAPI label-mask shape, counts, areas, and density outliers.")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()
    analysis_root = Path(__file__).resolve().parents[1]
    return run(analysis_root / args.config)


if __name__ == "__main__":
    raise SystemExit(main())
