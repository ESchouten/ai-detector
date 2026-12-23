"""Disk space."""

from aidetector.server.storage import GIB, Space, size_of, space_for


def test_space_is_low_under_two_gigabytes_or_a_twentieth_of_the_disk():
    assert Space(GIB, 20 * GIB).low
    assert Space(30 * GIB, 1000 * GIB).low
    assert not Space(3 * GIB, 40 * GIB).low


def test_the_space_is_known_before_there_is_a_recording(tmp_path):
    space = space_for(tmp_path / "detections" / "cow")
    assert 0 < space.free <= space.total


def test_a_folder_is_as_large_as_its_files_without_what_links_point_to(tmp_path):
    folder = tmp_path / "folder"
    assert size_of(folder) == 0
    (folder / "nested").mkdir(parents=True)
    (folder / "one").write_bytes(b"12345")
    (folder / "nested" / "two").write_bytes(b"123")
    (tmp_path / "large").write_bytes(b"x" * 1000)
    (folder / "link").symlink_to(tmp_path / "large")
    assert size_of(folder) == 8 + (folder / "link").lstat().st_size
