# 四色荧光共染定量统计工具 · Four-Color Immunofluorescence Colocalization Quantifier

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11 | 3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Unit%20Tests-55%20passed-brightgreen.svg)](#运行测试)

面向**四色免疫荧光切片（如胰岛/组织切片 DAPI + RFP + INS·SST + GCG）**的自动化细胞核分割、核外扩胞质定量、阳性阈值校准与一键 Excel 报告生成工具。

专为没有预先配置 Python 环境的科研人员设计：提供 **Windows 一键建环境脚本（`安装环境.bat`）** 与 **图形界面启动器（`启动.bat`）**，开箱即用。

---

## 核心特性

- **零门槛一键装配**：双击 `安装环境.bat` 自动检测 Python 3.11/3.12、创建独立 `.venv` 虚拟环境并安装全部依赖（支持离线 `wheelhouse/` 优先 + 联网自动回退）。
- **Cellpose 4 (`cpsam`) 细胞核分割**：基于 DAPI 蓝通道自动分割细胞核，支持加载已有 mask 或直接从原始 16-bit 单通道 TIFF / Leica `.lif` 批量处理。
- **严谨的胞质外扩与局部背景扣除**：支持按真实物理像素尺寸（`pixel_size_um`）进行核外扩（默认 3 µm）及局部背景环扣除，避免贴边细胞与背景漂移干扰。
- **阴性对照自动校准与阳性验证**：内置 `auto_calibrate.py` 与 `positive_validation.py`，支持排除角标区域、DAPI 曝光归一参考、AUC / Cliff's delta 独立评估，且默认不自动覆写正式配置。
- **一键可读 Excel 报告**：运行完成后自动输出包含「一页看懂 / 逐视野 / 逐细胞 / 参数与来源 / 运行日志」5 张工作表的 Excel 报告，也可随时双击 `导出Excel结果.bat` 重新导出。
- **内置 Prism 风格统计与科研制图（`prism_plot`）**：支持直接读取 CSV / XLSX 宽表、长表或时间序列（如 IPGTT），自动执行两组/多组统计检验（Student t / Welch t / Mann-Whitney / ANOVA / Kruskal-Wallis + 事后检验）与逐样本梯形 AUC 计算，一次导出 **600 DPI PNG + 矢量 SVG/PDF** 及可直接粘贴回 GraphPad Prism 的 `prism_ready.xlsx`。

---

## 快速开始（Windows 一键版）

### 1. 准备 Python
安装 **Python 3.12**（或 3.11，64 位），安装时务必勾选 **`Add python.exe to PATH`**：
https://www.python.org/downloads/windows/

### 2. 下载并一键安装依赖（仅首次）
```powershell
git clone https://github.com/MarkusRushB/pancreas-if-quant.git
cd pancreas-if-quant
```
双击运行 **`安装环境.bat`**（或在终端运行 `.\安装环境.bat`），脚本会自动：
1. 查找本机 Python 3.12 / 3.11；
2. 在项目目录下创建隔离虚拟环境 `.venv`；
3. 自动安装 `requirements.txt` 中的全部依赖（含 PyTorch 与 Cellpose 4）；
4. 执行 `launcher.py --check` 输出完整环境体检清单。

> 若本机有 NVIDIA 显卡，建议在激活 `.venv` 后按 [PyTorch 官网](https://pytorch.org/get-started/locally/) 安装对应 CUDA 版本的 `torch`，分割速度可显著提升。

### 3. 启动图形界面
双击 **`启动.bat`** 即可打开图形界面；如需单独排查依赖，双击 **`检查运行环境.bat`**。

### 4. Prism 风格统计检验与制图（可选）
统计完数据后，可直接用内置的 `run_prism_plot.py` 生成论文级柱状散点图、时间序列折线图、AUC 图与统计表：

```powershell
# 跑内置合成数据示例（柱状散点图 + IPGTT 折线/AUC）
python run_prism_plot.py --demo --output outputs/demo

# 从自己的 CSV 或 Excel 生成统计检验与 Prism 风格图
python run_prism_plot.py --input your_data.xlsx --output outputs/my_plot --error sd --ylabel "Positive cells (%)"
```

---

## 模型权重说明

由于 GitHub 单文件体积限制（100 MB），仓库本身不含 GB 级模型权重文件：
- **在线模式**：首次执行自动分割时，Cellpose 4 会自动拉取官方 `cpsam` 权重；
- **离线/自定义模型**：将 `cpsam` 或自定义微调模型（如 `pancreas_nuclei_v1`）放入 `models/` 目录即可，详见 [`models/README.md`](models/README.md)。

---

## 重要配置与使用注意

所有通道映射、像素尺寸、外扩距离与阈值均集中在 [`app/config/config.yaml`](app/config/config.yaml)：

| 参数 | 默认值 / 约定 | 说明 |
| --- | --- | --- |
| 输入格式 | **16-bit 单通道 TIFF** 或 Leica `.lif` | 请勿直接用 8-bit RGB 展示图（`*_SV.tif`）做正式定量 |
| 像素尺寸 | `pixel_size_um: 1.5384615384615385` | 请务必核对并替换为自己显微镜导出的实际 µm/px |
| 通道映射 | `ch00=DAPI`, `ch01=RFP`, `ch02=INS·SST`, `ch03=GCG` | 可在 `config.yaml` 中按实验体系自定义 |
| 阈值保护 | 默认 `threshold: null` | 未经阴性/单染校准前，`analyze.py` 会拒绝输出正式阳性判定，防止误用经验值 |

更多详细文档：
- 界面操作与目录结构：[`使用说明.md`](使用说明.md) / [`给朋友的说明.md`](给朋友的说明.md)
- Conda 手动安装与排错：[`安装说明.md`](安装说明.md)
- 批次自动校准与阳性验证：[`README_自动校准.md`](README_自动校准.md)
- Excel 报告字段说明：[`README_导出Excel.md`](README_导出Excel.md)

---

## 目录结构

```text
pancreas-if-quant/
├── app/
│   ├── config/          # config.yaml 与 auto_calibrate.yaml 配置
│   ├── scripts/         # GUI (ui_app.py)、统计分析、自动校准、Excel 导出脚本
│   ├── tests/           # 55 项单元测试（含四色定量与 prism_plot 统计制图）
│   └── vendor/          # 内置 openpyxl / et_xmlfile
├── prism_plot/          # Prism 风格统计检验、柱状散点/折线/AUC 绘图与 Excel 导出包
├── vendor/              # 内置 readlif 0.6.6（Leica LIF 读取）
├── models/              # 模型权重放置目录（见 models/README.md）
├── launcher.py          # 统一启动与环境自检入口
├── run_prism_plot.py    # Prism 风格统计制图独立命令行入口
├── 安装环境.bat          # Windows 一键创建 .venv 与安装依赖
├── 启动.bat              # 启动图形界面
├── 检查运行环境.bat      # 独立环境自检
├── 导出Excel结果.bat     # 导出最新或指定批次的 Excel 报告
└── requirements.txt     # Python 依赖清单
```

---

## 运行测试

```powershell
$env:PYTHONPATH = "$PWD;$PWD\app;$PWD\vendor"
.\.venv\Scripts\python.exe -m pytest -q app\tests
```

---

## 致谢与许可

- 本项目基于 [Cellpose](https://github.com/MouseLand/cellpose)、[readlif](https://github.com/nimne/readlif)、[tifffile](https://github.com/cgohlke/tifffile) 等优秀开源生态构建。
- 代码采用 [MIT License](LICENSE) 开源；本项目**不包含任何未发表实验图像或生物样本数据**。
