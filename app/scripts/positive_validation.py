"""Independent report only: freeze negative thresholds before evaluating positives."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.stats import rankdata
import tifffile
import yaml

from .auto_calibrate import discover, run


def separation_metrics(negative, positive, threshold):
    negative = np.asarray(negative, dtype=float)
    positive = np.asarray(positive, dtype=float)
    n, m = len(negative), len(positive)
    if not n or not m:
        return dict(negative_median=float(np.median(negative)) if n else None,
            negative_p95=float(np.percentile(negative, 95)) if n else None,
            positive_median=None, positive_p05=None, positive_p95=None,
            separation_auc=None, cliffs_delta=None, median_shift_in_negative_robust_sd=None,
            threshold_between_medians=None, threshold_in_p95_p05_gap=None)
    ranks = rankdata(np.concatenate([negative, positive]))
    auc = float((ranks[n:].sum() - m * (m + 1) / 2) / (n * m))
    neg_median, pos_median = float(np.median(negative)), float(np.median(positive))
    neg_p95, pos_p05 = float(np.percentile(negative, 95)), float(np.percentile(positive, 5))
    robust_sd = float(np.subtract(*np.percentile(negative, [75, 25]))) / 1.349
    return dict(negative_median=neg_median, negative_p95=neg_p95,
        positive_median=pos_median, positive_p05=pos_p05, positive_p95=float(np.percentile(positive, 95)),
        separation_auc=auc, cliffs_delta=2 * auc - 1,
        median_shift_in_negative_robust_sd=(pos_median - neg_median) / robust_sd if robust_sd > 0 else None,
        threshold_between_medians=bool(neg_median < threshold < pos_median),
        threshold_in_p95_p05_gap=bool(neg_p95 < threshold < pos_p05))


def make_report(calibration_dir, output):
    calibration_dir, output = Path(calibration_dir), Path(output)
    report = json.loads((calibration_dir / 'calibration.json').read_text(encoding='utf-8'))
    negative_paths = {str(Path(p).resolve()) for p in report['negative_images']}
    negatives, positives = [], {}
    for record in report['provenance']:
        cells = pd.read_csv(Path(record['prepared_dir']) / 'per_cell.csv')
        if str(Path(record['source']).resolve()) in negative_paths:
            negatives.append(cells)
        else:
            image_id = Path(record['source']).name.removesuffix('_ch00_SV.tif')
            positives[image_id] = (cells, Path(record['prepared_dir']))
    negative_cells = pd.concat(negatives, ignore_index=True)
    qc = output / 'qc'
    qc.mkdir(exist_ok=True)
    rows = []
    for marker, reference in report['reference'].items():
        metric = f'{marker}_background_corrected_median'
        neg = negative_cells[metric].to_numpy(float)
        marker_values, marker_thresholds, marker_flags = [], [], []
        for image_id, (cells, prepared) in positives.items():
            threshold_row = next(r for r in report['images'] if r['image_id'] == image_id and r['marker'] == marker)
            threshold = threshold_row['threshold_used']
            values = cells[metric].to_numpy(float)
            metrics = separation_metrics(neg, values, threshold)
            positive_rate = float(np.mean(values >= threshold)) if len(values) else None
            rows.append(dict(scope='per_image', image_id=image_id, marker=marker,
                positive_cell_count=len(values), negative_cell_count=len(neg), threshold_used=threshold,
                threshold_min=threshold, threshold_max=threshold,
                positive_rate=positive_rate, neg_p99=reference['neg_p99'],
                qc_warnings=threshold_row['warnings'], validation_status='measured' if len(values) else 'unavailable_no_detected_nuclei', **metrics))
            marker_values.append(values)
            marker_thresholds.append(np.full(len(values), threshold))
            marker_flags.append(metrics)
            dapi = tifffile.imread(prepared / 'DAPI.tif')
            marker_image = tifffile.imread(prepared / f'{marker}.tif')
            labels = tifffile.imread(prepared / 'mask.tif')
            labels[~np.isin(labels, cells.cell_id.to_numpy(int))] = 0
            boundary = ndi.maximum_filter(labels, size=3) != ndi.minimum_filter(labels, size=3)
            positive_ids = cells.loc[values >= threshold, 'cell_id'].to_numpy(int)
            overlay = np.zeros((*labels.shape, 4))
            overlay[boundary] = [0, 1, 1, .85]
            overlay[boundary & np.isin(ndi.maximum_filter(labels, size=3), positive_ids)] = [1, .2, .1, 1]
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            combined = np.concatenate([neg, values])
            bins = np.histogram_bin_edges(combined, bins=100)
            axes[0].hist(neg, bins=bins, density=True, alpha=.45, label='Negative (15 views)')
            if len(values):
                axes[0].hist(values, bins=bins, density=True, alpha=.5, label='Positive sample')
                axes[0].axvline(threshold, color='red', label=f'Current T={threshold:.3g}')
                axes[0].set_title(f'{marker}: positive={positive_rate:.2%}; AUC={metrics["separation_auc"]:.3f}')
            else:
                axes[0].axvline(reference['neg_p99'], color='orange', linestyle='--', label=f'Negative reference p99={reference["neg_p99"]:.3g}')
                axes[0].set_title(f'{marker}: NO DETECTED NUCLEI\nimage threshold / positive rate / AUC unavailable')
            focus = np.percentile(combined, [.1, 99.9])
            displayed_threshold = threshold if threshold is not None else reference['neg_p99']
            axes[0].set_xlim(min(focus[0], displayed_threshold) - 1, max(focus[1], displayed_threshold) + 1)
            axes[0].set_xlabel('background_corrected_median'); axes[0].set_ylabel('Density'); axes[0].legend()
            for axis, image, title in [(axes[1], dapi, 'DAPI nuclei'), (axes[2], marker_image, f'{marker} signal')]:
                low, high = np.percentile(image, [1, 99.8])
                axis.imshow(image, cmap='gray', vmin=low, vmax=max(high, low + 1)); axis.imshow(overlay)
                axis.set_title(title + '\ncyan: negative; red: positive cell boundary'); axis.axis('off')
            fig.suptitle(image_id + ' | candidate background threshold validation')
            fig.tight_layout(); fig.savefig(qc / f'{image_id}_{marker}_validation.png', dpi=140, bbox_inches='tight'); plt.close(fig)
        values = np.concatenate(marker_values)
        thresholds = np.concatenate(marker_thresholds)
        median_threshold = float(np.median(thresholds)) if len(thresholds) else None
        metrics = separation_metrics(neg, values, median_threshold)
        rows.append(dict(scope='pooled_3_images', image_id='ALL', marker=marker,
            positive_cell_count=len(values), negative_cell_count=len(neg),
            threshold_used=median_threshold, threshold_min=float(thresholds.min()) if len(thresholds) else None,
            threshold_max=float(thresholds.max()) if len(thresholds) else None,
            positive_rate=float(np.mean(values >= thresholds)) if len(values) else None,
            validation_status='measured' if len(values) else 'unavailable_no_detected_nuclei',
            neg_p99=reference['neg_p99'], qc_warnings='see_per_image_rows',
            **metrics))
    frame = pd.DataFrame(rows)
    frame.to_csv(output / 'positive_validation.csv', index=False, encoding='utf-8-sig')
    summary = frame[frame.scope == 'pooled_3_images']
    lines = ['# 阴性全量校准与阳性验证报告', '',
        '仅报告预览；不写正式配置，不接生产。阳性样本不参与参考 p99、bg_ref 或 DAPI 参考值计算。', '',
        f'阴性：{len(negative_paths)} 组，{len(negative_cells)} 个保留核；阳性验证：{len(positives)} 组。',
        '阳性仅包含 Series002、Series003、Series005，Series004（包括副本）及其余视野均未使用。', '',
        '| marker（沿用配置名） | 阴性 p99 | 阳性中位 | 阳性 p95 | 阳性率 | AUC | Cliff delta |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in summary.to_dict('records'):
        if row['positive_cell_count']:
            lines.append(f'| {row["marker"]} | {row["neg_p99"]:.4g} | {row["positive_median"]:.4g} | {row["positive_p95"]:.4g} | {row["positive_rate"]:.2%} | {row["separation_auc"]:.4f} | {row["cliffs_delta"]:.4f} |')
        else:
            lines.append(f'| {row["marker"]} | {row["neg_p99"]:.4g} | 无法计算 | 无法计算 | 无法计算 | 无法计算 | 无法计算 |')
    lines += ['', '## 指标口径与限制', '',
        f'- 阳性分割参数覆盖：{json.dumps(report["settings"].get("positive_segmentation", {}), ensure_ascii=False)}。阴性保持 normalize=True, flow_threshold=0.4, cellprob_threshold=0, min_size=15, diameter=None。若存在覆盖，则阳性分割参数与阴性不一致，仅判断强度分布是否高于阴性阈值，不直接比较两侧细胞数。',
        '- 强度均为共享 analyze_manifest_row 的 background_corrected_median，固定核外扩 3 µm；旧模型及可配置排除矩形沿用上一轮。',
        '- AUC=P(阳性组细胞强度>阴性组细胞强度)+0.5×并列概率；0.5 表示未呈现整体偏移，1 表示全部更高；Cliff delta=2×AUC−1。按细胞合并，仅作描述，不将同图细胞当独立生物重复推断显著性。',
        '- threshold_between_medians：阴性中位数<T<阳性组中位数；threshold_in_p95_p05_gap：阴性p95<T<阳性组p5，更严格。都是描述性检查，不是自动通过/不通过标准。',
        '- 对比负组使用原始背景校正分布；目标图阈值经过背景/DAPI校正。跨批展示强度偏移可能影响分离度，不能等同抗体特异性。',
        '- pooled 行的 threshold_used 为按细胞加权的阈值中位数，between/gap 标志针对该代表值；阳性率逐细胞使用其所属图阈值计算。真实逐图阈值及标志应看 per_image 行。',
        '- median_shift_in_negative_robust_sd=(阳性中位−阴性中位)/(阴性IQR/1.349)，阴性IQR为零则留空。',
        '- QC 每个marker/阳性视野各一张：阴阳分布、当前阈值线、DAPI核边界和marker信号边界；红色为判阳对象，青色为其他对象。',
        '- QC 阴阳直方图使用共同分箱，横轴聚焦合并分布p0.1—p99.9及阈值（尾部仍参与统计）；图像显示按p1—p99.8拉伸，仅用于看图，不修改测量数据。',
        '- marker 名沿用当前配置 RFP / INS_SST / GCG；目录名 ngn3-sst-gcg 不作为独立的抗体/通道身份确认。',
        '- SV 为带标记的RGB展示导出，定量强度/显示拉伸口径仍需复核。历史6445细胞及旧阈值基线均待重新确认，不作为验收真值。',
        '- 本次阳性组是用户指定的阳性样本，并不代表组内每个细胞均应对每个marker阳性；较低阳性率不能单独证明染色失败。', '',
        '- 若阳性视野未检出核：CSV 指标留空，状态为 unavailable_no_detected_nuclei，绝不填成0%阳性或分离度0；QC仅画阴性参考p99虚线，当前逐图阈值与细胞边界均不可得。汇总仅包含实际检出的细胞，不把无核视野当阴性细胞。', '',
        '完整候选阈值、来源、输入哈希和警报见 calibration/calibration.json；逐图/汇总统计见 positive_validation.csv。']
    (output / '报告.md').write_text('\n'.join(lines), encoding='utf-8')
    return frame


def main():
    parser = argparse.ArgumentParser(description='阴性参考固定后，独立验证阳性片；禁止配置写回')
    parser.add_argument('--config', default='app/config/config.yaml')
    parser.add_argument('--settings', default='app/config/auto_calibrate.yaml')
    parser.add_argument('--negative', required=True)
    parser.add_argument('--positive', required=True)
    parser.add_argument('--image-id', action='append', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--negative-cache', help='已完成默认参数基线的 calibration.json；校验输入哈希后只读复用阴性测量')
    parser.add_argument('--positive-params', help='仅阳性统一分割参数 YAML，不改变阴性或生产配置')
    args = parser.parse_args()
    out = Path(args.out).resolve()
    try:
        if out.exists():
            raise ValueError('请使用尚不存在的新输出目录')
        settings = yaml.safe_load(Path(args.settings).read_text(encoding='utf-8'))
        settings['negative_ref'] = str(Path(args.negative).resolve())
        settings['negative_subdirs'] = ['.']
        if args.negative_cache:
            settings['negative_cache_json'] = str(Path(args.negative_cache).resolve())
        if args.positive_params:
            settings['positive_segmentation'] = yaml.safe_load(Path(args.positive_params).read_text(encoding='utf-8'))
        negatives = discover(Path(args.negative), settings['channels'])
        if len(negatives) != 15:
            raise ValueError(f'要求阴性全部15组，实际发现{len(negatives)}组')
        groups = discover(Path(args.positive), settings['channels'])
        if len(args.image_id) != 3 or any(key not in groups for key in args.image_id):
            raise ValueError('需要三个有效且不同的阳性 image-id')
        if len(set(args.image_id)) != 3:
            raise ValueError('阳性 image-id 重复')
        out.mkdir(parents=True)
        settings_path = out / 'settings_snapshot.yaml'
        settings_path.write_text(yaml.safe_dump(settings, allow_unicode=True, sort_keys=False), encoding='utf-8')
        run(SimpleNamespace(config=args.config, settings=str(settings_path), batch=args.positive,
            out=str(out / 'calibration'), negative_ref=None, image_id=args.image_id,
            max_images=None, dapi_ref=True, write_config=False, allow_empty_validation=True))
        make_report(out / 'calibration', out)
        print(f'阳性验证报告完成: {out}', flush=True)
        return 0
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        print(f'错误: {exc}', flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
