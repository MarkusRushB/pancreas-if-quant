from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
import tifffile
import yaml

from .common import analyze_manifest_row, build_region_labels, enabled_markers, load_config

if 'Microsoft YaHei' in {f.name for f in font_manager.fontManager.ttflist}:
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'DejaVu Sans']


def exclusion_mask(shape, rectangles):
    mask = np.zeros(shape, dtype=bool)
    for rectangle in rectangles:
        if len(rectangle) != 4:
            raise ValueError('排除矩形必须为 [x0,y0,x1,y1]')
        x0, y0, x1, y1 = rectangle
        if not all(isinstance(v, int) for v in rectangle) or not (0 <= x0 < x1 <= shape[1] and 0 <= y0 < y1 <= shape[0]):
            raise ValueError(f'排除矩形越界或无效: {rectangle}; 图像尺寸 {shape}')
        mask[y0:y1, x0:x1] = True
    return mask


def discover(root, channels):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f'目录不存在: {root}')
    groups = {}
    for path in sorted(root.rglob('*')):
        if not path.is_file():
            continue
        match = re.fullmatch(r'(.+)_(ch\d\d)_SV\.tiff?', path.name, re.I)
        if match:
            key = str(path.parent.relative_to(root) / match[1])
            channel = match[2].lower()
            if channel in groups.setdefault(key, {}):
                raise ValueError(f'重复通道: {key} {channel}')
            groups[key][channel] = path
    if not groups:
        raise ValueError(f'目录没有 *_ch00_SV.tif 通道组: {root}')
    for key, group in groups.items():
        for name, mapping in channels.items():
            if mapping['channel'] not in group:
                raise ValueError(f'缺少通道: {root / key} {name} ({mapping["channel"]})')
    return groups


def corrected_threshold(neg_p99, bg_ref, bg_img, dapi_ratio, use_dapi):
    warnings = []
    ratio = bg_img / bg_ref if bg_ref > 0 else None
    if ratio is None:
        warnings.append('background_reference_zero_ratio_unavailable')
    elif not .5 <= ratio <= 2:
        warnings.append('background_ratio_out_of_range')
    threshold = neg_p99 * float(np.clip(ratio, .5, 2)) if ratio is not None else neg_p99
    method = 'negative_p99_background_multiplicative' if ratio is not None else 'negative_p99_no_ratio'
    if dapi_ratio is None:
        warnings.append('dapi_reference_zero_ratio_unavailable')
    elif not .8 <= dapi_ratio <= 1.25:
        warnings.append('dapi_ratio_out_of_range')
    elif use_dapi:
        threshold *= dapi_ratio ** .3
        method += '_dapi_damped'
    return {'background_ratio': ratio, 'threshold_bg': neg_p99 * float(np.clip(ratio, .5, 2)) if ratio is not None else neg_p99,
            'threshold_additive': neg_p99 + bg_img - bg_ref,
            'threshold_used': threshold, 'method': method, 'warnings': warnings}


def resolve_marker_regions(config, names):
    modes = {}
    expands = {}
    for name in names:
        marker_cfg = config['markers'][name]
        mode = marker_cfg.get('region_mode') or 'expanded_nucleus'
        modes[name] = mode
        if mode == 'nucleus':
            expands[name] = 0.0
        else:
            raw = marker_cfg.get('expand_distance_um')
            expands[name] = 3.0 if raw is None else float(raw)
    return modes, expands


def write_config(path, thresholds, expand_map=None):
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding='utf-8'))
    for marker, threshold in thresholds.items():
        data['markers'][marker]['threshold'] = float(threshold)
        if expand_map and marker in expand_map:
            data['markers'][marker]['expand_distance_um'] = float(expand_map[marker])
        else:
            data['markers'][marker].setdefault('expand_distance_um', 3.0)
        data['markers'][marker]['classification_metric'] = 'background_corrected_median'
    backup = path.with_name(path.name + '.bak-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    shutil.copy2(path, backup)
    temporary = path.with_name(path.name + '.auto-calibrate.tmp')
    temporary.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding='utf-8')
    temporary.replace(path)
    return backup


def run(args):
    config_path = Path(args.config).resolve()
    config = copy.deepcopy(load_config(config_path))
    settings_path = Path(args.settings).resolve()
    settings = yaml.safe_load(settings_path.read_text(encoding='utf-8'))
    names = enabled_markers(config)
    region_modes, expand_map = resolve_marker_regions(config, names)
    max_expand_um = max(expand_map.values(), default=3.0)
    channels = settings['channels']
    if set(channels) != {'DAPI', *names}:
        raise ValueError('settings.channels 必须包含 DAPI 及配置内所有启用 marker')
    batch = Path(args.batch).resolve()
    out = Path(args.out).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'输出目录非空，请使用新目录以保留追溯记录: {out}')
    if batch == out or batch in out.parents:
        raise ValueError('输出目录不能位于输入批次目录内')
    neg_local = batch / 'neg'
    if neg_local.is_dir():
        negative_roots = [neg_local]
        source = 'batch_negative'
    else:
        root = Path(args.negative_ref or settings['negative_ref']).resolve()
        negative_roots = [root / v for v in settings.get('negative_subdirs', ['view1', 'view2', 'view3'])]
        source = 'external_negative_background_only'
    groups = discover(batch, channels)
    if args.image_id:
        groups = {k: v for k, v in groups.items() if k in args.image_id}
        if len(groups) != len(set(args.image_id)):
            raise ValueError('指定的 image-id 不存在或不完整')
    groups = {k: v for k, v in groups.items() if not any(p.is_relative_to(neg_local) for p in v.values())}
    if not groups:
        raise ValueError('批次没有待校准图片')
    if args.max_images:
        groups = dict(list(groups.items())[:args.max_images])
    negative = {}
    empty_roots = []
    for root in negative_roots:
        if 'yangxing same value' in str(root).lower():
            raise ValueError('作废样本不能作为阴性参考')
        if not root.is_dir():
            raise ValueError(f'阴性参考目录不存在: {root}')
        if not any(root.rglob('*_ch00_SV.tif')):
            empty_roots.append(str(root))
            continue
        for key, group in discover(root, channels).items():
            negative[str(root / key)] = group
    if not negative:
        raise ValueError('阴性参考没有已导出的完整 TIFF 通道组（LIF 不会自动导出）')
    # A pilot measures only the same selected negative views, never all reference images.
    if args.max_images:
        chosen = {str(v['ch00'].resolve()) for v in groups.values()}
        matching = {k: v for k, v in negative.items() if str(v['ch00'].resolve()) in chosen}
        negative = matching if matching else dict(list(negative.items())[:args.max_images])
    model_path = Path(settings['model_path']).resolve()
    if not model_path.is_file():
        raise ValueError(f'旧模型不存在: {model_path}')
    from cellpose import models
    import cellpose
    import torch
    torch.manual_seed(0)
    np.random.seed(0)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    model = models.CellposeModel(gpu=torch.cuda.is_available(), pretrained_model=str(model_path))
    out.mkdir(parents=True, exist_ok=True)
    (out / 'qc').mkdir()
    cache = {}
    provenance = []
    reference_cache = {}
    if settings.get('negative_cache_json'):
        cached_report = json.loads(Path(settings['negative_cache_json']).read_text(encoding='utf-8'))
        expected = {str(g[channels['DAPI']['channel']].resolve()) for g in negative.values()}
        if expected != {str(Path(p).resolve()) for p in cached_report['negative_images']}:
            raise ValueError('缓存阴性来源与当前15组参考不一致')
        if cached_report['config_sha256'] != hashlib.sha256(config_path.read_bytes()).hexdigest():
            raise ValueError('缓存阴性测量的正式配置已变化')
        ignored = {'negative_cache_json', 'positive_segmentation'}
        if {k: v for k, v in settings.items() if k not in ignored} != {k: v for k, v in cached_report['settings'].items() if k not in ignored}:
            raise ValueError('缓存阴性测量的通道/排除区域/模型等配置已变化')
        reference_cache = {str(Path(r['source']).resolve()): r for r in cached_report['provenance'] if str(Path(r['source']).resolve()) in expected}
    def measure(group):
        identity = str(group[channels['DAPI']['channel']].resolve())
        if identity in cache:
            return cache[identity]
        if identity in reference_cache:
            record = reference_cache[identity]
            current_hashes = {name: hashlib.sha256(group[mapping['channel']].read_bytes()).hexdigest() for name, mapping in channels.items()}
            if current_hashes != record['source_sha256']:
                raise ValueError(f'阴性输入与缓存哈希不一致: {identity}')
            cells = pd.read_csv(Path(record['prepared_dir']) / 'per_cell.csv')
            cache[identity] = cells
            provenance.append(record)
            return cells
        image_dir = out / 'prepared' / f'{len(cache):03d}'
        image_dir.mkdir(parents=True)
        images = {}
        for name, mapping in channels.items():
            image = tifffile.imread(group[mapping['channel']])
            if image.ndim == 3 and image.shape[-1] == 3:
                image = image[..., mapping['rgb_component']]
            if image.ndim != 2 or not np.issubdtype(image.dtype, np.integer):
                raise ValueError(f'{identity}: 需要二维整数图或配置 RGB 分量')
            images[name] = image.copy()
        if len({a.shape for a in images.values()}) != 1:
            raise ValueError(f'{identity}: 通道尺寸不一致')
        dapi = images['DAPI']
        excluded = exclusion_mask(dapi.shape, settings['exclude_rectangles_px'])
        segmentation_input = dapi.copy()
        segmentation_input[excluded] = 0
        print(f'Segmenting {identity}', flush=True)
        is_reference = any(identity == str(g[channels['DAPI']['channel']].resolve()) for g in negative.values())
        parameters = dict(normalize=True, flow_threshold=.4, cellprob_threshold=0, min_size=15)
        if not is_reference:
            parameters.update(settings.get('positive_segmentation', {}))
        labels = np.asarray(model.eval(segmentation_input, **parameters)[0], dtype=np.int32)
        # Reject whole nuclei whose measurement or background ring could touch annotation pixels.
        margin = int(np.ceil((max_expand_um + float(config['analysis']['background_ring_outer_um'])) / float(config['pixel_size_um']))) + 1
        forbidden = ndi.maximum_filter(excluded, size=2 * margin + 1)
        removed = np.unique(labels[forbidden]); removed = removed[removed > 0]
        labels[np.isin(labels, removed)] = 0
        # Dense relabeling also bounds find_objects memory in the shared measurement routine.
        _, labels = np.unique(labels, return_inverse=True)
        labels = labels.reshape(dapi.shape).astype(np.int32)
        mask_path = image_dir / 'mask.tif'
        tifffile.imwrite(mask_path, labels)
        row = {'image_id': Path(identity).name.removesuffix('_ch00_SV.tif'),
               'sample_id': Path(identity).parent.name, 'field_id': '', 'status': 'ready',
               'mask_path': str(mask_path), 'active_markers': ';'.join(names)}
        for name, image in images.items():
            if name != 'DAPI':
                region = build_region_labels(labels, config['markers'][name], float(config['pixel_size_um']), expand_map[name])
                valid_bg = (~excluded) & (region == 0)
                if not np.any(valid_bg):
                    raise ValueError(f'{identity}: 排除区域外没有可用背景')
                image[excluded] = np.median(image[valid_bg])
            path = image_dir / f'{name}.tif'
            tifffile.imwrite(path, image)
            row['dapi_path' if name == 'DAPI' else f'{name}_path'] = str(path)
        for name in names:
            config['markers'][name]['threshold'] = None
            config['markers'][name]['region_mode'] = region_modes[name]
        result = analyze_manifest_row(row, config, allow_null_thresholds=True,
                                      expand_overrides_um=expand_map)
        cells = pd.DataFrame(result.per_cell)
        if cells.empty:
            negative_identity = any(identity == str(g[channels['DAPI']['channel']].resolve()) for g in negative.values())
            if negative_identity or not getattr(args, 'allow_empty_validation', False):
                raise ValueError(f'{identity}: 排除后没有细胞')
            cells = pd.DataFrame(columns=['image_id', 'cell_id', *[
                f'{name}_{metric}' for name in names for metric in ['background_corrected_median', 'local_background']]])
        ids = cells.cell_id.to_numpy(dtype=int)
        cells['dapi_nucleus_mean'] = ndi.mean(dapi, result.nucleus_labels, ids)
        cells.to_csv(image_dir / 'per_cell.csv', index=False)
        provenance.append({'source': identity, 'source_sha256': {
            name: hashlib.sha256(group[mapping['channel']].read_bytes()).hexdigest()
            for name, mapping in channels.items()},
                           'segmentation_parameters': parameters, 'sample_role': 'negative' if is_reference else 'positive',
                           'excluded_nuclei': len(removed), 'cell_count': len(cells),
                           'prepared_dir': str(image_dir), 'warnings': result.warnings})
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(dapi, cmap='gray')
        boundary = (ndi.maximum_filter(result.nucleus_labels, size=3) != ndi.minimum_filter(result.nucleus_labels, size=3))
        overlay = np.zeros((*dapi.shape, 4)); overlay[boundary] = [1, .1, .1, .8]
        overlay[excluded] = [1, 1, 0, .5]
        ax.imshow(overlay); ax.set_title(f'{row["image_id"]}: {len(cells)} nuclei; yellow=excluded')
        ax.axis('off'); fig.savefig(out / 'qc' / f'{len(cache):03d}_segmentation.png', bbox_inches='tight'); plt.close(fig)
        cache[identity] = cells
        return cells
    reference_cells = pd.concat([measure(g) for g in negative.values()], ignore_index=True)
    dapi_ref = float(reference_cells.dapi_nucleus_mean.median())
    if reference_cache:
        dapi_ref = cached_report['images'][0]['dapi_ref']
    references = {}
    for name in names:
        vals = reference_cells[f'{name}_background_corrected_median'].to_numpy(float)
        if not np.isfinite(vals).all():
            raise ValueError(f'{name}: 阴性细胞测量包含无效值')
        p95, p99, p995 = np.percentile(vals, [95, 99, 99.5])
        references[name] = dict(neg_p95=float(p95), neg_p99=float(p99), neg_p99_5=float(p995),
                                bg_ref=float(reference_cells[f'{name}_local_background'].median()), cell_count=len(vals))
    if reference_cache:
        if references != cached_report['reference']:
            raise ValueError('缓存阴性指标重算与冻结参考不一致')
        references = cached_report['reference']
    rows = []
    negative_paths = {str(g[channels['DAPI']['channel']].resolve()) for g in negative.values()}
    for index, (key, group) in enumerate(groups.items()):
        cells = measure(group)
        dapi_img = float(cells.dapi_nucleus_mean.median()) if len(cells) else None
        ratio = dapi_img / dapi_ref if dapi_ref > 0 and dapi_img is not None else None
        is_negative = str(group[channels['DAPI']['channel']].resolve()) in negative_paths
        for name in names:
            ref = references[name]
            bg_img = float(cells[f'{name}_local_background'].median()) if len(cells) else None
            if bg_img is None:
                rows.append(dict(image_id=key, marker=name, **ref, bg_img=None, dapi_ref=dapi_ref,
                    dapi_img=None, dapi_ratio=None, background_ratio=None, threshold_bg=None,
                    threshold_additive=None, threshold_used=None, method='unavailable_no_detected_nuclei',
                    image_cell_count=0, positive_rate=None, is_negative=is_negative,
                    warnings='no_detected_nuclei;threshold_and_validation_unavailable'))
                continue
            correction = corrected_threshold(ref['neg_p99'], ref['bg_ref'], bg_img, ratio, args.dapi_ref)
            values = cells[f'{name}_background_corrected_median'].to_numpy(float)
            if not np.isfinite(values).all():
                raise ValueError(f'{key}: {name} 测量包含无效值')
            positive = float(np.mean(values >= correction['threshold_used']))
            warnings = correction.pop('warnings')
            if is_negative and positive > .05:
                warnings.append('negative_positive_rate_gt_5_percent')
            if correction['threshold_used'] > np.percentile(values, 99):
                warnings.append('threshold_above_image_p99')
            if correction['threshold_used'] < np.percentile(values, 50):
                warnings.append('threshold_below_image_p50')
            if len(values) < 20:
                warnings.append('cell_count_lt_20')
            rows.append(dict(image_id=key, marker=name, **ref, bg_img=bg_img, dapi_ref=dapi_ref,
                             dapi_img=dapi_img, dapi_ratio=ratio, **correction, image_cell_count=len(values),
                             positive_rate=positive, is_negative=is_negative, warnings=';'.join(warnings)))
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.hist(values, bins=70, color='#376092')
            ax.axvline(correction['threshold_used'], color='red', label=f'T={correction["threshold_used"]:.3g}')
            ax.set_title(f'{key} / {name}\nCandidate background threshold; positive={positive:.2%}; N={len(values)}')
            ax.set_xlabel('background_corrected_median'); ax.set_ylabel('Cells'); ax.legend()
            fig.tight_layout(); fig.savefig(out / 'qc' / f'{index:03d}_{name}_distribution.png', bbox_inches='tight'); plt.close(fig)
    thresholds = pd.DataFrame(rows)
    thresholds.to_csv(out / 'thresholds.csv', index=False, encoding='utf-8-sig')
    logs = [{'image_id': r['image_id'], 'marker': r['marker'], 'message': r['warnings'] or 'OK'} for r in rows]
    logs += [{'image_id': root, 'marker': '', 'message': 'no_exported_TIFF_skipped_LIF_not_imported'} for root in empty_roots]
    pd.DataFrame(logs).to_csv(out / 'calibration_log.csv', index=False, encoding='utf-8-sig')
    write_candidates = {n: (float(thresholds.loc[thresholds.marker == n, 'threshold_used'].median())
                            if thresholds.loc[thresholds.marker == n, 'threshold_used'].notna().any() else None) for n in names}
    region_summary = ', '.join(
        f'{n}:{region_modes[n]}({expand_map[n]:g}um)' for n in names
    )
    report = dict(schema_version=1, threshold_status='候选背景阈值，未经阳性验证，需人工复核',
        historical_baseline_status='6445细胞及历史阈值：待重新确认，不作为验收真值',
        pilot=bool(args.max_images), negative_source=source, negative_roots=[str(p) for p in negative_roots],
        negative_images=[str(g[channels['DAPI']['channel']]) for g in negative.values()],
        empty_reference_roots=empty_roots, reference_cell_count=len(reference_cells),
        input_warning='SV RGB展示导出，提取配置分量；显示拉伸/饱和口径待确认',
        reference_reused_for_evaluation=any(r['is_negative'] for r in rows),
        settings=settings, settings_sha256=hashlib.sha256(settings_path.read_bytes()).hexdigest(),
        config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
        cellpose_version=cellpose.version, model_size=model_path.stat().st_size,
        measurement=f'analyze_manifest_row; background_corrected_median; {region_summary}',
        exclusion_policy='zero annotation before segmentation; remove whole nuclei within expansion+background halo; fill excluded marker pixels with valid global background median',
        reference=references, images=rows, provenance=provenance,
        config_write_policy='per-marker median of per-image threshold_used; static config does not implement per-image corrections',
        config_write_candidates=write_candidates, write_config_requested=args.write_config)
    (out / 'calibration.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    if args.write_config:
        if any(v is None for v in write_candidates.values()):
            raise ValueError('存在无法计算的阈值，禁止写回配置')
        backup = write_config(config_path, write_candidates, expand_map=expand_map)
        (out / 'config_backup.txt').write_text(str(backup), encoding='utf-8')
    print(f'候选背景阈值预览完成: {out}', flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description='批次候选背景阈值校准（默认预览，不是阳性验证）')
    parser.add_argument('--config', default='app/config/config.yaml')
    parser.add_argument('--settings', default='app/config/auto_calibrate.yaml')
    parser.add_argument('--batch', required=True)
    parser.add_argument('--negative-ref')
    parser.add_argument('--out', required=True)
    parser.add_argument('--image-id', action='append')
    parser.add_argument('--max-images', type=int)
    parser.add_argument('--dapi-ref', action='store_true')
    parser.add_argument('--write-config', action='store_true')
    args = parser.parse_args()
    if args.max_images is not None and args.max_images < 1:
        parser.error('--max-images 必须大于零')
    try:
        return run(args)
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        print(f'错误: {exc}', flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
