from __future__ import annotations

import argparse
from pathlib import Path

try:
    from .common import load_config, write_manifest
except ImportError:
    from common import load_config, write_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and validate mixed red+green / red+green+white manifests.")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()
    analysis_root = Path(__file__).resolve().parents[1]
    config = load_config(analysis_root / args.config)
    manifest = write_manifest(config)
    print(manifest[["image_id", "status", "error_message"]].to_string(index=False))
    print(f"Total: {len(manifest)}; ready: {int((manifest['status'] == 'ready').sum())}")
    print(f"Manifest: {(analysis_root / 'results' / 'file_manifest.csv').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
