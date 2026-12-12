# 批次自动校准（候选背景阈值）

新增模块 `app/scripts/auto_calibrate.py` 复用 `analyze_manifest_row` 的测量口径，按 `config.yaml` 中各 marker 的 `region_mode` 与 `expand_distance_um`（默认核外扩 3 µm）执行测量；未修改原 `calibrate.py`、`common.py`、GUI 或正式配置。历史 6445 细胞及旧阈值基线均为「待重新确认」，不用于当前验收。输出不是经过阳性验证的阳性阈值。

## 配置

独立配置 `app/config/auto_calibrate.yaml` 指定旧模型 `pancreas_nuclei_v1`、阴性参考目录、通道及 RGB 分量映射、排除矩形。INS 对应正式配置名 `INS_SST`，并不是把 ch01 换成原配置里的 green 通道。

排除矩形 `[x0,y0,x1,y1]` 使用像素坐标，左上包含、右下不包含。本次 1024×1024 SV 图配置为 `[850,950,1024,1024]`。其他导出尺寸或布局应先调整矩形，越界会明确报错。可设置多个矩形。

分割前将矩形内 DAPI 置零；分割后删除进入矩形及其安全边距的整个核。边距为「3 µm 扩展＋背景环外径」向上取整后再加 1 像素，确保保留细胞的局部测量和背景环不碰文字。marker 矩形用排除区外的全图背景中位数填充，避免共享流程的全图背景兜底被文字污染。QC 图黄色为排除区域，红线为核边界。

本模块按当前正式配置排除贴边核；Cellpose 使用旧模型及与小样对比一致的默认推理参数。没有采用分水岭。

## 运行

在工具根目录、已激活 `cellpose_cf` 的终端执行（PowerShell）：

```powershell
python -m app.scripts.auto_calibrate `
  --config app/config/config.yaml `
  --settings app/config/auto_calibrate.yaml `
  --batch './data/negative_control/view1' `
  --out validation_runs/auto_calibration_review_new `
  --image-id Project001_Series004 `
  --image-id Project001_Series005 `
  --image-id view2_Series001 `
  --max-images 3 --dapi-ref
```

`--max-images` 同时限制批次及阴性参考数量；当选中的批次图就是阴性参考时，优先复用这几张，且只分割测量一次。本次试跑明确只使用这 3 张，不是全量参考校准。删除该限制才会全量，当前未执行。

批次下有 `neg/` 时优先使用本批阴性；空 neg 会报错，不静默回退。否则使用 `--negative-ref` 或独立配置指定根目录下的 view1–view3。当前已导出 TIFF 都在 view1，view2、view3 内仅有 LIF，日志记录没有导出 TIFF，脚本不会自动解码 LIF。缺通道、重复通道、空目录或错误图像尺寸均报告错误并返回非零状态。中文、空格路径可直接使用引号。非空输出目录会拒绝使用，保留已有结果。

## 阈值与 QC

按阴性细胞池计算 p95/p99/p99.5，使用 p99 为基准。每图计算 local_background 中位数，并按图背景/参考背景之比（限制到 0.5–2.0）乘性校正，同时输出 `threshold_additive = p99 + bg_img - bg_ref` 供比较。

默认只记录 DAPI 核均值中位数之比；`--dapi-ref` 启用 ratio^0.3，且只在 0.8–1.25 内应用。超界仅报警。背景参考为零或 DAPI 参考为零时 ratio 记 null、报警并跳过对应乘法，不会除零。

按 `value >= threshold_used` 计算阳性率。日志记录阴性图阳性率超过 5%、背景/DAPI 比值超界、阈值高于每图 p99 或低于 p50、细胞数不足 20 等。由于离散强度和逐图校正，阴性阳性率不保证恰好 1%。这次参考图也参与预览评估，在 JSON 明确记录，不代表独立验证。

输出包括 `calibration.json`、`thresholds.csv`、`calibration_log.csv`、`qc/` 分布及分割图，以及 `prepared/` 中转换后的二维通道、mask 和细胞测量表，全部留在输出目录。

输入为 RGB SV 展示导出，按配置提取 DAPI 蓝、INS 灰、RFP 红、GCG 绿分量。显示拉伸与饱和是否适合正式定量仍需确认，不能把本次数值直接当作已验证阈值。

## 配置写回

默认绝不写入正式 config。显式添加 `--write-config` 后先保留 `config.yaml.bak-时间戳`，再写入每个 marker 的每图阈值中位数，并将对应测量指标及扩展距离设为当前校准口径。写回候选值始终在 JSON 的 `config_write_candidates` 可审查。

正式配置只有每 marker 一个静态阈值，不能表达逐图动态阈值；逐图结果以 JSON/CSV 为准，现有分析行为没有接入动态校正。写回只应在人工复核后显式执行。本次没有执行写回。可选 GMM 与批内阴性自动识别未实现。

## 测试

在 app 目录：`python -m pytest tests/test_auto_calibrate.py -q -p no:cacheprovider --basetemp=../validation_runs/新的测试临时目录`。

覆盖校正公式、DAPI 超界保护、零背景、排除矩形、空/缺通道目录、配置备份，以及使用假模型但真实共享测量流程的中文空格路径端到端预览和数值重复性。

## 第二步：15 组阴性与独立阳性验证

新增 `app/scripts/positive_validation.py`，先调用原新增校准模块仅用全部阴性计算参考分位数，再测量阳性组。此报告入口没有 `--write-config` 参数，固定不写回、不接生产。旧模型、排除矩形、测量及 DAPI 阻尼沿用第一步。

```powershell
python -m app.scripts.positive_validation `
  --negative './data/negative_control/view1' `
  --positive './data/positive_control/sample_01' `
  --image-id Project_Series002_ICC `
  --image-id Project_Series003_ICC `
  --image-id Project_Series005_ICC `
  --out validation_runs/auto_calibration_step2_新的目录
```

本入口要求 15 组阴性、3 个不同的阳性 image-id，且输出目录必须尚不存在。阳性片不会参与 p99、背景参考或 DAPI 参考。Series004 及其副本没有入选。

输出 `positive_validation.csv` 包含每图每 marker 和三图汇总，列出阳性组中位/p5/p95、阳性率、AUC、Cliff delta、阈值在两群中位数之间/严格阴性p95—阳性p5间隙内的布尔结果。汇总阳性率按各细胞所属图阈值计算；汇总行阈值与阈值间隙标志使用按细胞加权的阈值中位数，完整阈值及布尔结果看逐图行。

QC 位于输出根目录 `qc/`，每张阳性图×marker 一张，展示阴/阳分布、阈值线及 DAPI/marker 上的核边界。校准原始产物在 `calibration/`。方法定义、限制及数值摘要在 `报告.md`；原有历史基线继续标记待重新确认。AUC 为描述性分离度，不当作对生物重复的显著性检验，也不假设阳性样本内每个细胞都应对每个marker阳性。

验证片若无核：新增报告入口将统计留空并标记 `unavailable_no_detected_nuclei`；不会填为阳性率0%。默认单独运行 auto_calibrate 的无核报错行为不变。

经用户授权可为验证片提供 `--positive-params 某参数.yaml`；整组阳性统一使用一套参数，阴性默认参数不变。`--negative-cache 已完成基线/calibration/calibration.json` 可只读复用阴性测量，逐输入校验哈希并核对配置，阴性分位数必须与冻结参考完全一致，DAPI参考沿用冻结值。缓存目录及其 prepared 产物须一并保留。输出明确记录阳性分割参数与阴性不一致，只判断强度分布与阈值关系，不直接比较两侧细胞数。具体默认基线、候选参数和选参依据见 `validation_runs/positive_tuning_20261106/调参记录.md`。
