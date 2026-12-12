# 导出 Excel 报告

跑完一次分析后，结果会自动变成一份能看懂的 Excel。

## 三种拿到 Excel 的方式

1. **跑完自动就有**：UI 里点开始、跑完之后，日志里会多一行
   `Excel 结果：已生成：...`
   文件在 `统计结果\` 文件夹里，也在这次运行的目录下（`ui_runs\fluorescence_batch_...`）。
2. **双击 `导出Excel结果.bat`**：导出最新一次运行，并直接打开 Excel。
3. **导出某一次**：把那个 `fluorescence_batch_...` 文件夹拖到 `导出Excel结果.bat` 上。

> UI 里那个自动导出，需要**重启一次工具**才生效（改的是后台脚本）。

## Excel 里有什么

| 工作表 | 内容 |
| --- | --- |
| 一页看懂 | 每个样本一行：视野数、DAPI 细胞总数、RFP 阳性、RFP∩INS·SST 双阳及占比、RFP∩GCG 双阳及占比，还有一句人话总结 |
| 逐视野 | 每个视野的明细（可筛选） |
| 逐细胞 | 每个细胞的三通道强度与判定（数据多，放最后） |
| 参数与来源 | 像素尺寸、阈值口径、运行时间、Python 版本 |
| 运行日志 | 警告与错误；没问题是空的 |

## 阈值口径（重要）

`RFP=260 / INS·SST=140 / GCG=460` 是人工比对出来的参考值，**不是**用阴性或单染对照组确认的正式阈值。
要做组间比较，建议先补对照组，或在论文里注明这一口径。

## 坏了怎么办

- 提示 `openpyxl` 找不到：`app\vendor\` 里带了 openpyxl，脚本会自动加进路径；若仍缺失可执行 `pip install openpyxl` 或提交 Issue。
- 提示找不到运行目录：双击那个 `.bat` 时把 `fluorescence_batch_...` 文件夹一起拖上去。
- Excel 打不开：文件在 `统计结果\` 里，先确认它有多大（正常 500KB 上下）。

## 相关文件

- `app\scripts\make_excel_report.py` —— 生成 Excel 的脚本
- `app\scripts\ui_backend.py` —— 跑完自动调它（找 `make_excel_report`）
- `export_excel.ps1` + `导出Excel结果.bat` —— 手动导出的入口
