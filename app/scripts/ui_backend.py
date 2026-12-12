from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Callable

import numpy as np
import tifffile
import yaml


CHANNEL_KEYS = ("DAPI", "RFP", "INS_SST", "GCG")
CHANNEL_COLORS = {"DAPI": "blue", "RFP": "red", "INS_SST": "green", "GCG": "white"}
DEFAULT_CHANNEL_INDEX = {"DAPI": 0, "GCG": 1, "RFP": 2, "INS_SST": 3}


@dataclass
class ImportJob:
    image_id: str
    source_kind: str
    source_path: str
    channels: dict[str, str]
    original_channels: dict[str, str] = field(default_factory=dict)
    mask_path: str = ""
    lif_index: int | None = None
    lif_name: str = ""
    status: str = "ready"
    message: str = ""


@dataclass
class BatchSettings:
    source_path: str
    mask_dir: str
    output_root: str
    pixel_size_um: float = 0.649365234
    diameter_px: float = 6.0
    cellprob_threshold: float = -4.0
    flow_threshold: float = 1.2
    min_size_px: int = 3
    expand_distance_um: float = 3.0
    rfp_threshold: float = 260.0
    ins_sst_threshold: float = 140.0
    gcg_threshold: float = 460.0
    exclude_border_cells: bool = True
    generate_missing_masks: bool = True
    use_gpu: bool = True
    apply_y7_series005_override: bool = True
    hash_inputs: bool = True
    channel_indices: dict[str, int] | None = None


def safe_image_id(value: str) -> str:
    value = re.sub(r"(?i)_ICC(?:_overlay)?$", "", value.strip())
    value = re.sub(r"(?i)\.tiff?$", "", value)
    value = re.sub(r"[^0-9A-Za-z._'-]+", "_", value).strip("_")
    match = re.search(r"(?i)Series(\d+)", value)
    if match:
        prefix = value[: match.start()].rstrip("_-")
        series = f"Series{int(match.group(1)):03d}"
        return f"{prefix}_{series}" if prefix else series
    return value or "image"


def _channel_from_name(name: str, channel_map: dict[int, str]) -> tuple[str, str] | None:
    standard = re.fullmatch(r"(?i)(.+)\.tiff? \((blue|red|green|white|gray)\)\.tiff?", name)
    if standard:
        color = standard.group(2).lower()
        channel = {"blue": "DAPI", "red": "RFP", "green": "INS_SST", "white": "GCG", "gray": "GCG"}[color]
        return safe_image_id(standard.group(1)), channel

    numbered = re.fullmatch(r"(?i)(.+?)[_-]ch0?([0-9]+)(?:_SV)?\.tiff?", name)
    if numbered:
        index = int(numbered.group(2))
        if index in channel_map:
            return safe_image_id(numbered.group(1)), channel_map[index]

    stem = re.sub(r"(?i)\.tiff?$", "", name)
    tokens = [
        (r"(?i)(.+?)[_-](?:DAPI|blue)$", "DAPI"),
        (r"(?i)(.+?)[_-](?:RFP|red)$", "RFP"),
        (r"(?i)(.+?)[_-](?:INS(?:_?SST)?|SST|green)$", "INS_SST"),
        (r"(?i)(.+?)[_-](?:GCG|white|gray|grey)$", "GCG"),
    ]
    for pattern, channel in tokens:
        match = re.fullmatch(pattern, stem)
        if match:
            return safe_image_id(match.group(1)), channel
    return None


def _mask_id(path: Path) -> str | None:
    match = re.fullmatch(r"(?i)(.+)_DAPI_cp_masks\.tiff?", path.name)
    return safe_image_id(match.group(1)) if match else None


def scan_tiff_folder(
    source: Path,
    mask_dir: Path | None = None,
    channel_indices: dict[str, int] | None = None,
) -> list[ImportJob]:
    if not source.is_dir():
        raise ValueError(f"不是有效文件夹：{source}")
    indices = channel_indices or DEFAULT_CHANNEL_INDEX
    channel_map = {int(index): channel for channel, index in indices.items()}
    grouped: dict[str, dict[str, str]] = {}
    folder_id = safe_image_id(source.name)
    for path in sorted(source.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".tif", ".tiff"}:
            continue
        parsed = _channel_from_name(path.name, channel_map)
        if parsed:
            image_id, channel = parsed
            if re.fullmatch(r"(?i)Series\d+", image_id):
                image_id = f"{folder_id}_{image_id}"
            grouped.setdefault(image_id, {})[channel] = str(path.resolve())

    masks: dict[str, str] = {}
    search_mask_dir = mask_dir if mask_dir and mask_dir.is_dir() else source
    for path in sorted(search_mask_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}:
            image_id = _mask_id(path)
            if image_id:
                masks[image_id] = str(path.resolve())

    jobs = []
    for image_id, channels in sorted(grouped.items()):
        missing = [name for name in CHANNEL_KEYS if name not in channels]
        jobs.append(
            ImportJob(
                image_id=image_id,
                source_kind="independent_tiff_channels",
                source_path=str(source.resolve()),
                channels=channels,
                original_channels=channels.copy(),
                mask_path=masks.get(image_id, ""),
                status="ready" if not missing else "incomplete",
                message="" if not missing else f"缺少通道：{', '.join(missing)}",
            )
        )
    return jobs


def _lif_channel_count(image) -> int:
    channels = getattr(image, "channels", None)
    if isinstance(channels, int):
        return channels
    if channels is not None:
        try:
            return len(channels)
        except TypeError:
            pass
    dims = getattr(image, "dims", None)
    for key in ("c", "C"):
        value = getattr(dims, key, None)
        if value is not None:
            return int(value)
    return 4


def scan_lif_file(
    source: Path,
    mask_dir: Path | None = None,
    channel_indices: dict[str, int] | None = None,
) -> list[ImportJob]:
    if not source.is_file() or source.suffix.lower() != ".lif":
        raise ValueError(f"不是有效 LIF 文件：{source}")
    try:
        from readlif.reader import LifFile
    except ImportError as exc:
        raise RuntimeError("导入 LIF 需要安装 readlif（pip install readlif）。") from exc

    indices = channel_indices or DEFAULT_CHANNEL_INDEX
    required_count = max(indices.values()) + 1
    lif = LifFile(str(source))
    parent_id = safe_image_id(source.parent.name)
    masks: dict[str, str] = {}
    if mask_dir and mask_dir.is_dir():
        for path in sorted(mask_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}:
                mask_image_id = _mask_id(path)
                if mask_image_id:
                    masks[mask_image_id] = str(path.resolve())
    jobs = []
    for index, image in enumerate(lif.get_iter_image()):
        name = str(getattr(image, "name", f"Image{index + 1:03d}"))
        channel_count = _lif_channel_count(image)
        if channel_count < required_count:
            continue
        base_id = safe_image_id(name)
        image_id = base_id if base_id.lower().startswith(parent_id.lower()) else f"{parent_id}_{base_id}"
        jobs.append(
            ImportJob(
                image_id=image_id,
                source_kind="raw_lif_independent_channels",
                source_path=str(source.resolve()),
                channels={},
                mask_path=masks.get(image_id, ""),
                lif_index=index,
                lif_name=name,
                status="ready",
                message=f"LIF 图像 #{index}: {name}; {channel_count} channels",
            )
        )
    return jobs


def scan_source(
    source: Path,
    mask_dir: Path | None = None,
    channel_indices: dict[str, int] | None = None,
) -> list[ImportJob]:
    if source.is_file() and source.suffix.lower() == ".lif":
        return scan_lif_file(source, mask_dir, channel_indices)
    return scan_tiff_folder(source, mask_dir, channel_indices)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _extract_lif_jobs(
    source: Path,
    jobs: list[ImportJob],
    output_dir: Path,
    channel_indices: dict[str, int],
    log: Callable[[str], None],
) -> None:
    from readlif.reader import LifFile

    lif = LifFile(str(source))
    images = list(lif.get_iter_image())
    for job in jobs:
        if job.lif_index is None:
            continue
        image = images[job.lif_index]
        for channel in CHANNEL_KEYS:
            index = int(channel_indices[channel])
            array = np.asarray(image.get_frame(z=0, t=0, c=index, m=0))
            if array.ndim != 2:
                raise ValueError(f"{job.image_id} 通道 {channel} 不是二维图像：{array.shape}")
            destination = output_dir / f"{job.image_id}.tif ({CHANNEL_COLORS[channel]}).tif"
            tifffile.imwrite(destination, array)
            job.channels[channel] = str(destination.resolve())
        log(f"已提取：{job.image_id}")


def _copy_tiff_jobs(jobs: list[ImportJob], output_dir: Path, log: Callable[[str], None]) -> None:
    for job in jobs:
        for channel in CHANNEL_KEYS:
            source = Path(job.channels[channel])
            destination = output_dir / f"{job.image_id}.tif ({CHANNEL_COLORS[channel]}).tif"
            if source.resolve() != destination.resolve():
                shutil.copy2(source, destination)
            job.channels[channel] = str(destination.resolve())
        log(f"已导入：{job.image_id}")


def _copy_existing_masks(jobs: list[ImportJob], mask_dir: Path, log: Callable[[str], None]) -> None:
    for job in jobs:
        if not job.mask_path:
            continue
        source = Path(job.mask_path)
        destination = mask_dir / f"{job.image_id}_DAPI_cp_masks.tif"
        shutil.copy2(source, destination)
        job.mask_path = str(destination.resolve())
        log(f"已复制现有 mask：{job.image_id}")


def _generate_masks(
    jobs: list[ImportJob],
    mask_dir: Path,
    settings: BatchSettings,
    log: Callable[[str], None],
    progress: Callable[[int, int], None],
) -> None:
    missing = [job for job in jobs if not job.mask_path]
    if not missing:
        return
    if not settings.generate_missing_masks:
        raise ValueError("存在缺失 mask；请提供 mask 文件夹或启用自动生成。")
    try:
        from cellpose import models
    except ImportError as exc:
        raise RuntimeError("当前 Python 环境未安装 Cellpose。") from exc

    model = models.CellposeModel(gpu=settings.use_gpu, pretrained_model="cpsam")
    for index, job in enumerate(missing, start=1):
        dapi = tifffile.imread(job.channels["DAPI"])
        diameter = settings.diameter_px
        if settings.apply_y7_series005_override and job.image_id.lower() == "y7_series005":
            diameter = 5.5
        labels = np.asarray(
            model.eval(
                dapi,
                channels=[0, 0],
                diameter=diameter,
                cellprob_threshold=settings.cellprob_threshold,
                flow_threshold=settings.flow_threshold,
                min_size=settings.min_size_px,
            )[0]
        )
        destination = mask_dir / f"{job.image_id}_DAPI_cp_masks.tif"
        dtype = np.uint16 if int(labels.max()) <= np.iinfo(np.uint16).max else np.uint32
        tifffile.imwrite(destination, labels.astype(dtype, copy=False))
        job.mask_path = str(destination.resolve())
        log(f"已分割：{job.image_id}，{int(labels.max())} 个核，diameter={diameter:g}")
        progress(index, len(missing))


def _write_provenance(
    jobs: list[ImportJob],
    provenance_dir: Path,
    settings: BatchSettings,
    log: Callable[[str], None],
) -> None:
    rows = []
    hash_cache: dict[str, str] = {}
    for job in jobs:
        source_paths = sorted(
            set(job.original_channels.values())
            | ({job.source_path} if job.source_kind.startswith("raw_lif") else set())
        )
        for value in source_paths:
            path = Path(value)
            if settings.hash_inputs and path.is_file():
                hash_cache.setdefault(str(path), sha256_file(path))
        rows.append(
            {
                "image_id": job.image_id,
                "source_kind": job.source_kind,
                "formal_analysis_allowed": True,
                "pixel_size_um": settings.pixel_size_um,
                "quality_warning": "阈值为已保存的人工比对参考；正式统计前仍建议用对照组确认。",
                "source_path": job.source_path,
                "source_sha256": hash_cache.get(job.source_path, ""),
                "original_DAPI_path": job.original_channels.get("DAPI", job.source_path),
                "original_RFP_path": job.original_channels.get("RFP", job.source_path),
                "original_INS_SST_path": job.original_channels.get("INS_SST", job.source_path),
                "original_GCG_path": job.original_channels.get("GCG", job.source_path),
                "DAPI_path": job.channels["DAPI"],
                "RFP_path": job.channels["RFP"],
                "INS_SST_path": job.channels["INS_SST"],
                "GCG_path": job.channels["GCG"],
                "mask_path": job.mask_path,
            }
        )
    with (provenance_dir / "channel_provenance.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    files = []
    for job in jobs:
        for role, value in job.original_channels.items():
            path = Path(value)
            files.append(
                {
                    "image_id": job.image_id,
                    "role": f"SOURCE_{role}",
                    "path": str(path),
                    "size_bytes": path.stat().st_size,
                    "modified_time": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
                    "sha256": hash_cache.get(str(path), ""),
                }
            )
        for role, value in [*job.channels.items(), ("MASK", job.mask_path)]:
            path = Path(value)
            files.append(
                {
                    "image_id": job.image_id,
                    "role": role,
                    "path": str(path),
                    "size_bytes": path.stat().st_size,
                    "modified_time": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
                    "sha256": sha256_file(path) if settings.hash_inputs else "",
                }
            )
    with (provenance_dir / "input_file_manifest.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(files[0].keys()))
        writer.writeheader()
        writer.writerows(files)
    log("已生成通道来源和文件哈希清单。")


def _write_config(task_dir: Path, settings: BatchSettings) -> Path:
    config = {
        "paths": {
            "project_root": ".",
            "original_dir": "original",
            "channel_dir": "channels",
            "channel_provenance_manifest": "provenance/channel_provenance.csv",
            "mask_dirs": ["masks"],
            "model_path": "models/cpsam",
            "results_dir": "results",
            "logs_dir": "logs",
        },
        "file_matching": {
            "channel_regex": r"^(?P<raw_id>.+)\.tif \((?P<channel>blue|red|green|white)\)\.tif$",
            "mask_regexes": [r"^(?P<raw_id>.+)_DAPI_cp_masks\.tif$"],
        },
        "pixel_size_um": settings.pixel_size_um,
        "reference_marker": "RFP",
        "comparison_markers": ["INS_SST", "GCG"],
        "analysis": {
            "allow_derived_rgb_channels": False,
            "exclude_border_cells": settings.exclude_border_cells,
            "background_ring_inner_um": 0.0,
            "background_ring_outer_um": 3.0,
            "min_background_pixels": 20,
            "qc_max_cell_labels": 250,
        },
        "calibration": {
            "expand_distances_um": [2.0, 3.0, 4.0],
            "percentiles": [50, 75, 90, 95, 97.5, 99],
            "negative_control_manifest": None,
        },
        "markers": {
            "RFP": {
                "role": "reference",
                "source_channel": "red",
                "display_color": [255, 60, 60],
                "region_mode": "expanded_nucleus",
                "expand_distance_um": settings.expand_distance_um,
                "classification_metric": "background_corrected_median",
                "threshold": settings.rfp_threshold,
            },
            "INS_SST": {
                "role": "comparison",
                "source_channel": "green",
                "display_color": [40, 230, 80],
                "region_mode": "expanded_nucleus",
                "expand_distance_um": settings.expand_distance_um,
                "classification_metric": "background_corrected_median",
                "threshold": settings.ins_sst_threshold,
            },
            "GCG": {
                "role": "comparison",
                "source_channel": "white",
                "display_color": [255, 255, 255],
                "region_mode": "expanded_nucleus",
                "expand_distance_um": settings.expand_distance_um,
                "classification_metric": "background_corrected_median",
                "threshold": settings.gcg_threshold,
            },
        },
    }
    config_path = task_dir / "config" / "run_config.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with config_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, allow_unicode=True, sort_keys=False)
    return config_path


def _package_versions() -> dict[str, str]:
    result = {}
    for name in ("numpy", "pandas", "tifffile", "scipy", "Pillow", "matplotlib", "PyYAML", "cellpose", "readlif"):
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = "not-installed"
    return result


def run_batch(
    settings: BatchSettings,
    jobs: list[ImportJob],
    log: Callable[[str], None] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> Path:
    log = log or (lambda message: None)
    progress = progress or (lambda current, total: None)
    selected = [job for job in jobs if job.status == "ready"]
    if not selected:
        raise ValueError("没有可运行的完整四通道任务。")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = Path(settings.output_root).expanduser().resolve()
    task_dir = output_root / f"fluorescence_batch_{timestamp}"
    counter = 1
    while task_dir.exists():
        task_dir = output_root / f"fluorescence_batch_{timestamp}_{counter}"
        counter += 1
    channel_dir = task_dir / "channels"
    mask_dir = task_dir / "masks"
    provenance_dir = task_dir / "provenance"
    for directory in (channel_dir, mask_dir, provenance_dir, task_dir / "logs"):
        directory.mkdir(parents=True, exist_ok=True)

    record_path = provenance_dir / "run_record.json"
    record = {
        "run_id": task_dir.name,
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "status": "running",
        "settings": asdict(settings),
        "jobs": [asdict(job) for job in selected],
        "environment": {
            "python": sys.executable,
            "python_version": sys.version,
            "platform": platform.platform(),
            "packages": _package_versions(),
        },
    }
    record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        source = Path(settings.source_path)
        channel_indices = settings.channel_indices or DEFAULT_CHANNEL_INDEX
        if source.is_file() and source.suffix.lower() == ".lif":
            _extract_lif_jobs(source, selected, channel_dir, channel_indices, log)
        else:
            _copy_tiff_jobs(selected, channel_dir, log)
        _copy_existing_masks(selected, mask_dir, log)
        _generate_masks(selected, mask_dir, settings, log, progress)
        _write_provenance(selected, provenance_dir, settings, log)
        config_path = _write_config(task_dir, settings)

        analysis_script = Path(__file__).with_name("analyze.py")
        command = [sys.executable, "-u", str(analysis_script), "--config", str(config_path)]
        log("开始计算逐细胞强度和共表达结果……")
        completed = subprocess.run(
            command,
            cwd=str(Path(__file__).resolve().parents[1]),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
            check=False,
        )
        (task_dir / "logs" / "analysis_console.log").write_text(
            completed.stdout + ("\nSTDERR:\n" + completed.stderr if completed.stderr else ""), encoding="utf-8"
        )
        if completed.stdout.strip():
            log(completed.stdout.strip())
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.strip() or completed.stdout.strip() or "分析失败")

        record.update(
            {
                "status": "completed",
                "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "config_path": str(config_path),
                "analysis_command": command,
                "output_path": str(task_dir / "results"),
                "jobs": [asdict(job) for job in selected],
            }
        )
        record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        # 顺手导出一份看得懂的 Excel（失败不影响主流程）
        try:
            import subprocess as _sp
            report_script = Path(__file__).with_name("make_excel_report.py")
            rep = _sp.run(
                [sys.executable, str(report_script), "--run", str(task_dir)],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
                check=False,
            )
            for line in (rep.stdout or "").strip().splitlines():
                if "已生成" in line:
                    log("Excel 结果：" + line.strip())
            if rep.returncode != 0:
                log("Excel 导出失败（不影响统计结果）：" + (rep.stderr or rep.stdout or "")[:300])
        except Exception as exc:  # noqa: BLE001
            log(f"Excel 导出失败（不影响统计结果）：{type(exc).__name__}: {exc}")

        log(f"批处理完成：{task_dir}")
        return task_dir
    except Exception as exc:
        record.update(
            {
                "status": "failed",
                "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "error": f"{type(exc).__name__}: {exc}",
                "jobs": [asdict(job) for job in selected],
            }
        )
        record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        raise

