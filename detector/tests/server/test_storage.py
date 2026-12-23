"""Disk space, and what is cleared to free it."""

import hashlib
import os

from aidetector.server.storage import Space, clear_model_cache, disk_space, folder_size

GIB = 1024**3
DOWNLOADED = "https://models.example/yolo26l.onnx"


def key(model):
    return hashlib.sha256(model.encode()).hexdigest()[:16]


def test_space_is_low_under_two_gigabytes_or_five_percent_and_known_before_the_first_recording(
    tmp_path,
):
    assert Space(GIB, 100 * GIB).low
    assert not Space(3 * GIB, 40 * GIB).low
    assert Space(30 * GIB, 1000 * GIB).low
    space = disk_space(tmp_path / "detections" / "not yet")
    assert 0 < space.available <= space.total


def test_a_folder_size_counts_its_files_without_what_links_point_to(tmp_path):
    assert folder_size(tmp_path / "none") is None
    (tmp_path / "nested").mkdir()
    (tmp_path / "one").write_bytes(b"12345")
    (tmp_path / "nested" / "two").write_bytes(b"123")
    big = tmp_path.parent / f"{tmp_path.name}-outside"
    big.write_bytes(b"x" * 1000)
    os.symlink(big, tmp_path / "link")
    assert folder_size(tmp_path) == 8 + (tmp_path / "link").lstat().st_size


def test_clearing_models_keeps_those_the_settings_name_and_removes_prepared_and_unused_downloads(
    tmp_path,
):
    models = tmp_path / "models"
    for folder in (
        key(DOWNLOADED),
        key("https://models.example/old.onnx"),
        "prepared/abc",
        "own",
        "notes",
    ):
        (models / folder).mkdir(parents=True)
        (models / folder / "file").write_bytes(b"m")
    (models / "readme.txt").write_text("kept")
    settings = {
        "detectors": {"barn": {"yolo": {"model": DOWNLOADED}, "dino": None}},
        "individuals": {"cow": {"model": "models/own/reid.onnx"}},
    }
    clear_model_cache(tmp_path, settings)
    assert sorted(path.name for path in models.iterdir()) == [
        key(DOWNLOADED),
        "notes",
        "own",
        "readme.txt",
    ]
    clear_model_cache(tmp_path / "elsewhere", settings)
