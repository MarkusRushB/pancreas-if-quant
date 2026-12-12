from __future__ import annotations

import argparse
import inspect
from pathlib import Path

import numpy as np
import tifffile

try:
    from .common import load_config, project_path, read_tiff_2d, write_manifest
except ImportError:
    from common import load_config, project_path, read_tiff_2d, write_manifest


def _label_dtype(labels: np.ndarray):
    return np.uint16 if int(labels.max()) <= np.iinfo(np.uint16).max else np.uint32


def main() -> int:
    parser = argparse.ArgumentParser(description="Optionally generate missing DAPI masks with pancreas_nuclei_v1.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--generate", action="store_true", help="Actually run Cellpose. Without this flag, only report missing masks.")
    parser.add_argument("--image-id", action="append", dest="image_ids")
    parser.add_argument("--experiment-type", choices=["red_green", "red_green_white"])
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    analysis_root = Path(__file__).resolve().parents[1]
    config = load_config(analysis_root / args.config)
    manifest = write_manifest(config)
    missing = manifest[manifest["error_message"].str.contains("missing_mask", na=False)]
    if args.image_ids:
        missing = missing[missing["image_id"].isin(args.image_ids)]
    if args.experiment_type:
        missing = missing[missing["experiment_type"] == args.experiment_type]
    if missing.empty:
        print("No missing masks found.")
        return 0
    print("Missing masks:")
    print(missing[["image_id", "dapi_path", "error_message"]].to_string(index=False))
    if not args.generate:
        print("No files changed. Re-run with --generate to invoke Cellpose.")
        return 0

    try:
        from cellpose import models
    except ImportError as exc:
        raise SystemExit("Cellpose is not installed in this Python environment. Run this helper in the existing Cellpose environment.") from exc

    model_path = project_path(config, config["paths"]["model_path"])
    if not model_path.exists():
        raise FileNotFoundError(f"Cellpose model not found: {model_path}")
    output_dir = project_path(config, config["paths"]["mask_dirs"][0])
    output_dir.mkdir(parents=True, exist_ok=True)
    model = models.CellposeModel(gpu=args.gpu, pretrained_model=str(model_path))
    for _, row in missing.iterrows():
        image_id = str(row["image_id"])
        output_path = output_dir / f"{image_id}_DAPI_cp_masks.tif"
        if output_path.exists() and not args.overwrite:
            print(f"Skip existing output: {output_path}")
            continue
        dapi = read_tiff_2d(Path(row["dapi_path"]))
        eval_kwargs = {"channels": [0, 0]} if "channels" in inspect.signature(model.eval).parameters else {}
        result = model.eval(dapi, **eval_kwargs)
        labels = np.asarray(result[0])
        tifffile.imwrite(output_path, labels.astype(_label_dtype(labels), copy=False))
        print(f"Wrote: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
