from pathlib import Path

import yaml

from scripts.ui_backend import BatchSettings, _write_config, scan_lif_file, scan_tiff_folder


def touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"test")


def test_scan_numbered_channels_and_mask(tmp_path: Path):
    source = tmp_path / "y7"
    masks = tmp_path / "masks"
    for channel in range(4):
        touch(source / f"Series002_ch0{channel}_SV.tif")
    touch(masks / "y7_Series002_DAPI_cp_masks.tif")

    jobs = scan_tiff_folder(source, masks)

    assert len(jobs) == 1
    assert jobs[0].image_id == "y7_Series002"
    assert set(jobs[0].channels) == {"DAPI", "RFP", "INS_SST", "GCG"}
    assert jobs[0].mask_path.endswith("y7_Series002_DAPI_cp_masks.tif")
    assert jobs[0].status == "ready"


def test_scan_standard_channel_names(tmp_path: Path):
    source = tmp_path / "channels"
    for color in ("blue", "red", "green", "white"):
        touch(source / f"sample_A.tif ({color}).tif")

    jobs = scan_tiff_folder(source)

    assert len(jobs) == 1
    assert jobs[0].image_id == "sample_A"
    assert jobs[0].status == "ready"


def test_scan_reports_missing_channel(tmp_path: Path):
    source = tmp_path / "sample"
    for token in ("DAPI", "RFP", "GCG"):
        touch(source / f"field_01_{token}.tif")

    jobs = scan_tiff_folder(source)

    assert len(jobs) == 1
    assert jobs[0].status == "incomplete"
    assert "INS_SST" in jobs[0].message


def test_generated_config_uses_saved_reference_parameters(tmp_path: Path):
    settings = BatchSettings(source_path="input", mask_dir="", output_root=str(tmp_path))

    config_path = _write_config(tmp_path, settings)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert config["markers"]["RFP"]["threshold"] == 260.0
    assert config["markers"]["INS_SST"]["threshold"] == 140.0
    assert config["markers"]["GCG"]["threshold"] == 460.0
    assert config["markers"]["RFP"]["expand_distance_um"] == 3.0


def test_scan_lif_associates_existing_mask(tmp_path: Path, monkeypatch):
    source = tmp_path / "y7" / "Project.lif"
    masks = tmp_path / "masks"
    touch(source)
    touch(masks / "y7_Series005_DAPI_cp_masks.tif")

    class FakeImage:
        name = "Series005_ICC"
        channels = 4

    class FakeLifFile:
        def __init__(self, _path):
            pass

        def get_iter_image(self):
            return iter([FakeImage()])

    import readlif.reader

    monkeypatch.setattr(readlif.reader, "LifFile", FakeLifFile)
    jobs = scan_lif_file(source, masks)

    assert len(jobs) == 1
    assert jobs[0].image_id == "y7_Series005"
    assert jobs[0].mask_path.endswith("y7_Series005_DAPI_cp_masks.tif")
