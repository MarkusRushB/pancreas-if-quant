# Models Directory / 模型权重目录

由于 GitHub 单文件体积上限为 100 MB，本仓库不包含原始模型权重文件（单个权重约 1.1 GB）。

## 方式一：首次运行自动下载官方 `cpsam`（推荐）
直接启动工具并运行自动分割时，Cellpose 4 会自动下载官方 `cpsam` 权重到 `~/.cellpose/models/cpsam`。

## 方式二：离线放置本地权重
如果已持有本地权重文件（例如 `cpsam` 或自定义微调模型 `pancreas_nuclei_v1`），直接复制到本目录即可：

```text
models/
├── cpsam
└── pancreas_nuclei_v1
```

启动器 `launcher.py` 会自动检测 `models/cpsam` 并设置 `CELLPOSE_LOCAL_MODELS_PATH`，无需额外配置。
