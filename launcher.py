from __future__ import annotations

import importlib
import json
import os
import runpy
import sys
from importlib import metadata
from pathlib import Path


ROOT = Path(__file__).resolve().parent
APP_DIR = ROOT / "app"
SCRIPT_DIR = APP_DIR / "scripts"
VENDOR_DIR = ROOT / "vendor"


def _prepare_paths() -> None:
    for path in (VENDOR_DIR, SCRIPT_DIR):
        if path.is_dir():
            sys.path.insert(0, str(path))
    cache_dir = ROOT / "cache"
    (cache_dir / "matplotlib").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir / "matplotlib"))
    bundled_model = ROOT / "models" / "cpsam"
    if bundled_model.is_file():
        os.environ["CELLPOSE_LOCAL_MODELS_PATH"] = str(bundled_model.parent)


def environment_report() -> tuple[dict[str, object], list[str]]:
    required = {
        "numpy": "numpy",
        "pandas": "pandas",
        "tifffile": "tifffile",
        "scipy": "scipy",
        "Pillow": "PIL",
        "matplotlib": "matplotlib",
        "PyYAML": "yaml",
        "cellpose": "cellpose",
        "readlif": "readlif",
        "tkinter": "tkinter",
    }
    packages: dict[str, str] = {}
    missing: list[str] = []
    for distribution, module in required.items():
        try:
            importlib.import_module(module)
            if distribution == "tkinter":
                packages[distribution] = "available"
            else:
                try:
                    packages[distribution] = metadata.version(distribution)
                except metadata.PackageNotFoundError:
                    packages[distribution] = "bundled"
        except Exception as exc:
            packages[distribution] = f"unavailable: {type(exc).__name__}: {exc}"
            missing.append(distribution)

    gpu_available = False
    gpu_name = ""
    try:
        import torch

        gpu_available = bool(torch.cuda.is_available())
        if gpu_available:
            gpu_name = str(torch.cuda.get_device_name(0))
    except Exception:
        pass

    model_dir = Path(os.environ.get("CELLPOSE_LOCAL_MODELS_PATH", Path.home() / ".cellpose" / "models"))
    model_path = model_dir / "cpsam"
    report: dict[str, object] = {
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "package_root": str(ROOT),
        "packages": packages,
        "gpu_available": gpu_available,
        "gpu_name": gpu_name,
        "cpsam_model": str(model_path),
        "cpsam_model_exists": model_path.is_file(),
    }
    return report, missing


def _show_error(message: str) -> None:
    try:
        from tkinter import messagebox

        messagebox.showerror("四色荧光统计工具无法启动", message)
    except Exception:
        print(message, file=sys.stderr)


def main() -> int:
    _prepare_paths()
    report, missing = environment_report()
    check_only = "--check" in sys.argv
    if check_only:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if missing:
            print("\n缺失依赖：" + "、".join(missing))
            return 1
        if not report["cpsam_model_exists"]:
            print("\n提示：未找到 CPSAM 权重；加载已有 mask 不受影响，自动分割前需准备权重。")
        return 0

    if missing:
        _show_error(
            "运行环境缺少以下组件：\n\n"
            + "、".join(missing)
            + "\n\n请运行“检查运行环境.bat”，并按使用说明修复环境。"
        )
        return 1

    if not (SCRIPT_DIR / "ui_app.py").is_file():
        _show_error(f"程序文件不完整：{SCRIPT_DIR / 'ui_app.py'}")
        return 1

    os.chdir(ROOT)
    runpy.run_path(str(SCRIPT_DIR / "ui_app.py"), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
