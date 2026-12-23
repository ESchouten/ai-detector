"""The recordings the detector made, as people look through and review them."""

import json
import os
import sys
from datetime import date

import pytest

from aidetector.server.problems import Problem
from aidetector.server.recordings import Address, Archive, Filter

TIMESTAMP = "2026-09-22T10-00-00.000000"
METADATA = {
    "timestamp": TIMESTAMP,
    "validated": True,
    "confidence": 0.9,
    "confidences": {"cow": 0.9},
    "detections": 1,
    "start": "2026-09-22T10:00:00",
    "end": "2026-09-22T10:00:02",
    "duration": 2,
}
ADDRESS = Address(category="cow", folder="approved", timestamp=TIMESTAMP)


@pytest.fixture
def root(tmp_path):
    return tmp_path / "detections"


def record(root, category="cow", folder="approved", timestamp=TIMESTAMP, **metadata):
    event = root / category / folder / timestamp
    event.mkdir(parents=True, exist_ok=True)
    (event / "metadata.json").write_text(
        json.dumps({**METADATA, "timestamp": timestamp, **metadata})
    )
    return event


@pytest.fixture
def event(root):
    event = record(root)
    (event / "video.mp4").write_text("0123456789")
    return event


def everything(archive, **filter):
    return archive.page(Filter(**filter), 0, 24)


def test_a_review_overrules_the_check_is_kept_in_the_metadata_and_can_be_taken_back(
    root, event
):
    original = (event / "metadata.json").read_text()
    archive = Archive(root)
    rejected = archive.review(ADDRESS, False, "web")
    assert rejected.stage == "rejected"
    assert rejected.validated is True, "the AI's verdict stays"
    assert rejected.review.source == "web"
    saved = json.loads((event / "metadata.json").read_text())
    assert {**saved, "review": {**saved["review"], "reviewed_at": ""}} == {
        **METADATA,
        "review": {"validated": False, "source": "web", "reviewed_at": ""},
    }
    assert sorted(p.name for p in event.iterdir()) == ["metadata.json", "video.mp4"]
    assert archive.locations(Filter(stage="approved")) == []
    assert len(archive.locations(Filter(stage="rejected"))) == 1

    restarted = Archive(root)
    assert everything(restarted).items[0].stage == "rejected"
    restored = restarted.review(ADDRESS, None, "web")
    assert restored.stage == "approved"
    assert restored.review is None
    assert json.loads((event / "metadata.json").read_text()) == json.loads(original)
    assert (event / "video.mp4").read_text() == "0123456789"


def test_every_copy_of_one_event_shares_its_review(root, event):
    event_id = "a" * 32
    record(root, event_id=event_id)
    record(root, "second category", "unvalidated", event_id=event_id)
    archive = Archive(root)
    assert archive.review_event("b" * 32, True, "telegram") is False
    assert archive.review_event(event_id, True, "telegram") is True
    archive.review(ADDRESS, False, "web")
    items = everything(archive).items
    assert len(items) == 2
    assert all(
        item.stage == "rejected" and item.review.source == "web" for item in items
    )


def test_reviewing_refuses_what_is_outside_or_missing_without_making_folders(
    root, event
):
    archive = Archive(root)
    for category in ["..", "missing"]:
        with pytest.raises((Problem, FileNotFoundError)):
            archive.review(
                Address(category=category, folder="approved", timestamp=TIMESTAMP),
                True,
                "web",
            )
    assert archive.categories() == ["cow"]


def test_removing_a_recording_takes_its_files_and_nothing_outside_the_archive(
    root, event
):
    archive = Archive(root)
    with pytest.raises(Problem, match="recording_gone"):
        archive.remove(ADDRESS.model_copy(update={"category": ".."}))
    archive.remove(ADDRESS)
    assert not event.exists()
    assert everything(archive).items == []
    with pytest.raises(Problem, match="recording_gone"):
        archive.remove(ADDRESS)


def test_a_review_that_cannot_be_read_hides_the_recording_and_is_never_replaced(
    root, event
):
    damaged = json.dumps({**METADATA, "review": {"validated": "false"}})
    (event / "metadata.json").write_text(damaged)
    archive = Archive(root)
    page = everything(archive)
    assert (len(page.items), page.unreadable) == (0, 1)
    with pytest.raises(ValueError):
        archive.review(ADDRESS, True, "web")
    assert (event / "metadata.json").read_text() == damaged


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
def test_a_review_keeps_the_permissions_the_detector_gave_the_metadata(root, event):
    os.chmod(event / "metadata.json", 0o644)
    Archive(root).review(ADDRESS, True, "web")
    assert (event / "metadata.json").stat().st_mode & 0o777 == 0o644


def test_filters_and_pages_go_by_category_and_stage(root, event):
    record(root, "sheep")
    record(root, "cow", "rejected")
    (root / "cow" / ".pending" / "event-in-progress").mkdir(parents=True)
    archive = Archive(root)
    assert archive.categories() == ["cow", "sheep"]
    first = archive.page(Filter(), 0, 2)
    second = archive.page(Filter(), first.next, 2)
    assert (first.more, second.more) == (True, False)
    seen = {(r.category, r.folder, r.timestamp) for r in [*first.items, *second.items]}
    assert len(seen) == 3
    assert [r.stage for r in first.items] == ["approved", "rejected"]
    assert archive.page(Filter(category="sheep", stage="rejected"), 0, 10).items == []
    with pytest.raises(Problem, match="invalid_category"):
        archive.page(Filter(category=".."), 0, 10)


def test_a_damaged_recording_leaves_the_others_readable_and_a_repair_is_picked_up(
    root, event
):
    assert Archive(root / "missing").categories() == []
    (event / "metadata.json").write_text("{broken")
    record(root, timestamp="2026-09-21T10-00-00.000000")
    archive = Archive(root)
    first = everything(archive)
    assert (len(first.items), first.unreadable, first.next) == (1, 1, 2)
    (event / "metadata.json").write_text(
        json.dumps({**METADATA, "duration": "invalid"})
    )
    assert everything(archive).unreadable == 1
    (event / "metadata.json").write_text(json.dumps(METADATA))
    repaired = everything(archive)
    assert (len(repaired.items), repaired.unreadable) == (2, 0)


def test_days_are_chosen_as_the_recordings_are_named(root, event):
    record(root, timestamp="2026-09-21T23-59-59.000000")
    record(root, timestamp="2026-09-23T00-00-00.000000")
    archive = Archive(root)
    found = archive.page(
        Filter(since=date(2026, 9, 22), until=date(2026, 9, 22)), 0, 24
    )
    assert [r.timestamp for r in found.items] == [TIMESTAMP]
    old, revision = archive.before(date(2026, 9, 22))
    assert [a.timestamp for a in old] == ["2026-09-21T23-59-59.000000"]
    record(root, timestamp="2026-09-20T10-00-00.000000")
    with pytest.raises(Problem, match="recordings_changed"):
        archive.remove_before(date(2026, 9, 22), revision)
    _, revision = archive.before(date(2026, 9, 22))
    assert archive.remove_before(date(2026, 9, 22), revision) == 2
    assert [r.timestamp for r in everything(archive).items] == [
        "2026-09-23T00-00-00.000000",
        TIMESTAMP,
    ]


def test_files_outside_the_archive_are_never_reached(root, event, tmp_path):
    archive = Archive(root)
    (tmp_path / "secret").mkdir()
    (tmp_path / "secret" / "metadata.json").write_text("{}")
    (root / "linked").mkdir()
    (root / "linked" / "approved").symlink_to(
        tmp_path / "secret", target_is_directory=True
    )
    for segments in [
        ("..", "secret", "metadata.json"),
        ("linked", "approved", "metadata.json"),
    ]:
        with pytest.raises(Problem, match="recording_gone"):
            archive.path(*segments)
    assert (
        archive.path("cow", "approved", TIMESTAMP, "video.mp4")
        == (event / "video.mp4").resolve()
    )


def test_an_export_holds_the_clip_and_details_or_only_the_photo_without_boxes(
    root, event
):
    for name in ["clean.jpg", "image.jpg", "notes.txt"]:
        (event / name).write_text(name)
    archive = Archive(root)
    assert [p.name for p in archive.files(ADDRESS, photos_only=False)] == [
        "clean.jpg",
        "image.jpg",
        "metadata.json",
        "video.mp4",
    ]
    assert [p.name for p in archive.files(ADDRESS, photos_only=True)] == [
        "clean.jpg",
        "metadata.json",
    ]


def test_who_is_in_a_recording_is_as_named_now_and_a_guess_is_no_name(root, event):
    def recorded(timestamp, sighting, name, candidates=(), **extra):
        individual = {
            "track": 1,
            "label": "cow",
            "sighting": sighting,
            "name": name,
            "candidates": [{"name": n, "score": 0.42} for n in candidates],
        }
        record(root, timestamp=timestamp, individuals=[individual], **extra)

    event_id = "e" * 32
    kept, renamed, named_later, deleted, guessed = (str(n) * 32 for n in range(1, 6))
    recorded("2026-09-22T12-00-00.000000", kept, "Bella", event_id=event_id)
    recorded("2026-09-22T11-00-00.000000", renamed, "Bella")
    recorded("2026-09-22T10-30-00.000000", named_later, None)
    recorded("2026-09-22T09-30-00.000000", deleted, "Bella")
    recorded("2026-09-22T09-00-00.000000", guessed, None, candidates=["Bella"])
    now = {renamed: "Clara", named_later: "Bella", deleted: None}

    def name_of(individual):
        return now.get(individual.sighting, individual.name)

    archive = Archive(root)
    first = archive.page(Filter(individual="Bella"), 0, 1, name_of)
    second = archive.page(Filter(individual="Bella"), first.next, 2, name_of)
    assert (first.more, second.more) == (True, False)
    assert [r.timestamp for r in [*first.items, *second.items]] == [
        "2026-09-22T12-00-00.000000",
        "2026-09-22T10-30-00.000000",
    ]
    clara = archive.locations(Filter(individual="Clara"), name_of)
    assert [location.address.timestamp for location in clara] == [
        "2026-09-22T11-00-00.000000"
    ]
    # A recording of when there was one kind is of that kind, and a goat can have the same name.
    assert [
        len(archive.locations(Filter(individual="Bella", kind=kind), name_of))
        for kind in ["cow", "goat"]
    ] == [2, 0]
    assert archive.review_event(event_id, False, "telegram")
    rejected = archive.locations(Filter(stage="rejected", individual="Bella"), name_of)
    assert [location.address.timestamp for location in rejected] == [
        "2026-09-22T12-00-00.000000"
    ]
