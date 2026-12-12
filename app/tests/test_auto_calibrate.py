import numpy as np
import pytest
from scripts.auto_calibrate import corrected_threshold, exclusion_mask, discover, write_config


def test_correction_and_dapi_guard():
    r = corrected_threshold(10, 4, 20, 1.1, True)
    assert r['threshold_used'] == pytest.approx(20 * 1.1 ** .3)
    assert r['threshold_additive'] == 26
    assert 'background_ratio_out_of_range' in r['warnings']
    assert corrected_threshold(10, 4, 4, 2, True)['threshold_used'] == 10
    assert corrected_threshold(10, 0, 4, None, True)['threshold_used'] == 10


def test_rectangles():
    mask = exclusion_mask((20, 30), [[20, 10, 30, 20]])
    assert mask.sum() == 100
    with pytest.raises(ValueError, match='矩形'):
        exclusion_mask((20, 30), [[0, 0, 40, 20]])


def test_empty_and_missing_channel(tmp_path):
    with pytest.raises(ValueError, match='没有'):
        discover(tmp_path, {'DAPI': {'channel': 'ch00'}, 'RFP': {'channel': 'ch02'}})
    (tmp_path / '中文 空格_ch00_SV.tif').touch()
    with pytest.raises(ValueError, match='ch02'):
        discover(tmp_path, {'DAPI': {'channel': 'ch00'}, 'RFP': {'channel': 'ch02'}})


def test_config_backup(tmp_path):
    path = tmp_path / 'config.yaml'
    original = 'markers:\n  RFP:\n    threshold: null\n'
    path.write_text(original, encoding='utf-8')
    backup = write_config(path, {'RFP': 12.5})
    assert backup.read_text(encoding='utf-8') == original
    assert '12.5' in path.read_text(encoding='utf-8')


def test_preview_end_to_end_and_repeatability(tmp_path, monkeypatch):
    import json
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    import tifffile
    import yaml
    from scripts.auto_calibrate import run

    batch = tmp_path / '中文 空格批次'
    batch.mkdir()
    for channel in range(4):
        image = np.full((64, 64), 5, np.uint8)
        image[10:18, 10:18] = 30 + channel
        image[56:62, 56:62] = 255
        tifffile.imwrite(batch / f'视野_ch{channel:02d}_SV.tif', image)
    source = Path(__file__).resolve().parents[1] / 'config'
    config = yaml.safe_load((source / 'config.yaml').read_text(encoding='utf-8'))
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(yaml.safe_dump(config), encoding='utf-8')
    before = config_path.read_bytes()
    settings = yaml.safe_load((source / 'auto_calibrate.yaml').read_text(encoding='utf-8'))
    settings.update(model_path=str(config_path), negative_ref=str(batch), negative_subdirs=['.'],
                    exclude_rectangles_px=[[55, 55, 64, 64]], positive_segmentation={'diameter': 5.5})
    settings_path = tmp_path / 'settings.yaml'
    settings_path.write_text(yaml.safe_dump(settings), encoding='utf-8')
    class Model:
        def __init__(self, **kwargs):
            pass
        def eval(self, image, **kwargs):
            assert not image[55:, 55:].any()
            assert 'diameter' not in kwargs  # The fixture is negative: positive-only settings must not leak.
            labels = np.zeros(image.shape, np.int32)
            labels[10:18, 10:18] = 1
            labels[56:62, 56:62] = 2
            return (labels,)
    monkeypatch.setitem(sys.modules, 'cellpose', SimpleNamespace(version='test', models=SimpleNamespace(CellposeModel=Model)))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(manual_seed=lambda _: None,
                        cuda=SimpleNamespace(is_available=lambda: False)))
    reports = []
    for index in range(2):
        out = tmp_path / f'preview{index}'
        args = SimpleNamespace(config=str(config_path), settings=str(settings_path), batch=str(batch),
            out=str(out), negative_ref=None, image_id=None, max_images=1, dapi_ref=True, write_config=False)
        assert run(args) == 0
        report = json.loads((out / 'calibration.json').read_text(encoding='utf-8'))
        assert report['reference_cell_count'] == 1
        assert report['provenance'][0]['excluded_nuclei'] == 1
        assert len(list((out / 'qc').glob('*.png'))) == 4
        assert (out / 'calibration_log.csv').is_file()
        reports.append(report)
    assert reports[0]['reference'] == reports[1]['reference']
    assert reports[0]['images'] == reports[1]['images']
    assert config_path.read_bytes() == before


def test_custom_region_mode_and_expand_distance(tmp_path, monkeypatch):
    import json
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    import tifffile
    import yaml
    from scripts.auto_calibrate import run

    batch = tmp_path / 'custom_region_batch'
    batch.mkdir()
    # Nucleus at [20:28, 20:28] has value 40; surrounding ring outside nucleus has value 200.
    for channel in range(4):
        image = np.full((64, 64), 5, np.uint8)
        image[16:32, 16:32] = 200 if channel == 1 else 5
        image[20:28, 20:28] = 40
        tifffile.imwrite(batch / f'view_ch{channel:02d}_SV.tif', image)

    source = Path(__file__).resolve().parents[1] / 'config'
    config = yaml.safe_load((source / 'config.yaml').read_text(encoding='utf-8'))
    config['markers']['RFP']['region_mode'] = 'nucleus'
    config['markers']['INS_SST']['region_mode'] = 'expanded_nucleus'
    config['markers']['INS_SST']['expand_distance_um'] = 5.0
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(yaml.safe_dump(config), encoding='utf-8')

    settings = yaml.safe_load((source / 'auto_calibrate.yaml').read_text(encoding='utf-8'))
    settings.update(model_path=str(config_path), negative_ref=str(batch), negative_subdirs=['.'],
                    exclude_rectangles_px=[[58, 58, 64, 64]])
    settings_path = tmp_path / 'settings.yaml'
    settings_path.write_text(yaml.safe_dump(settings), encoding='utf-8')

    class Model:
        def __init__(self, **kwargs):
            pass

        def eval(self, image, **kwargs):
            labels = np.zeros(image.shape, np.int32)
            labels[20:28, 20:28] = 1
            return (labels,)

    monkeypatch.setitem(sys.modules, 'cellpose', SimpleNamespace(version='test', models=SimpleNamespace(CellposeModel=Model)))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(manual_seed=lambda _: None,
                        cuda=SimpleNamespace(is_available=lambda: False)))

    out = tmp_path / 'out_custom'
    args = SimpleNamespace(config=str(config_path), settings=str(settings_path), batch=str(batch),
        out=str(out), negative_ref=None, image_id=None, max_images=1, dapi_ref=False, write_config=False)
    assert run(args) == 0
    report = json.loads((out / 'calibration.json').read_text(encoding='utf-8'))
    # RFP is nucleus-only, so its median intensity should reflect nucleus (~40-5=35), not the 200 ring.
    assert report['reference']['RFP']['neg_p99'] < 100
    assert 'RFP:nucleus(0um)' in report['measurement']
    assert 'INS_SST:expanded_nucleus(5um)' in report['measurement']

    backup = write_config(config_path, {'INS_SST': 55.0}, expand_map={'INS_SST': 5.0})
    assert backup.is_file()
    updated = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    assert updated['markers']['INS_SST']['expand_distance_um'] == 5.0
    assert updated['markers']['INS_SST']['threshold'] == 55.0
