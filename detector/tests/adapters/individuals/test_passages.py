"""Unit and integration tests for causal pre-label passage logging."""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from aidetector.adapters.individuals import tracking as tracking_module
from aidetector.adapters.individuals.embedding import EmbeddingModel, model_key
from aidetector.adapters.individuals.passages import (
    PASSAGE_FILE,
    PASSAGE_ROTATED,
    PassageLog,
    cancel_passage_record,
    score_passage_vectors,
)
from aidetector.adapters.individuals.places import ProviderPlace
from aidetector.adapters.individuals.readers import TextReader
from aidetector.adapters.individuals.records import NamesFile
from aidetector.adapters.individuals.register import Register
from aidetector.adapters.individuals.scoring import Gallery, NamedSighting
from aidetector.adapters.individuals.tracking import TrackIdentifier
from aidetector.application.ports import camera_id
from aidetector.configuration import DepartureConfig, IndividualsConfig, ReaderConfig
from aidetector.domain.models import BoundingBox, Observation
from tests.support.individuals import READER_RULES, cow
from tests.support.onnx_model import write_embedding_model, write_reader_models

SOURCE = "rtsp://user:secret@camera.invalid/stream"
COATS = {
    "412": (0, 0, 255),
    "233": (0, 255, 0),
    "87": (255, 0, 0),
    "15": (0, 255, 255),
}
BARN = (110, 128, 146)
PLACES = [
    (20, 40, 80, 100),
    (100, 40, 160, 100),
    (180, 40, 240, 100),
    (250, 40, 310, 100),
]
ROBOT_EXIT = (50 / 320, 70 / 240)
DEPARTURE = DepartureConfig(
    appeared_max=2.0,
    inside_min=2.0,
    named_max=360.0,
    early_max=15.0,
    repeat_max=60.0,
)


def _outlined(obs: Observation) -> Observation:
    return replace(
        obs,
        boxes=tuple(
            replace(
                box,
                outline=(
                    (box.x1, box.y1),
                    (box.x2, box.y1),
                    (box.x2, box.y2),
                    (box.x1, box.y2),
                ),
            )
            for box in obs.boxes
        ),
    )


def _obs(
    moment: datetime,
    cows: list[tuple[int, str | tuple[int, int, int], tuple[int, int, int, int]]],
    *,
    monochrome: bool = False,
) -> Observation:
    bg = (128, 128, 128) if monochrome else BARN
    image = np.full((240, 320, 3), bg, np.uint8)
    boxes = []
    for track_id, coat, (x1, y1, x2, y2) in cows:
        colour = COATS.get(coat, coat) if isinstance(coat, str) else coat
        if monochrome:
            gray = int(round(sum(colour) / 3))
            colour = (gray, gray, gray)
        image[y1:y2, x1:x2] = colour
        boxes.append(BoundingBox(x1, y1, x2, y2, "cow", 0.9, track_id))
    return _outlined(Observation(moment, image, {"cow": 0.9}, tuple(boxes)))


def _register(
    root: Path,
    *,
    recognising: bool = True,
    tags: str | None = None,
    pictures: dict | None = None,
) -> Register:
    model_path = root / "model.onnx"
    if not model_path.exists():
        write_embedding_model(model_path)
    config = IndividualsConfig.model_validate(
        cow() | ({} if pictures is None else {"pictures": pictures})
    )
    key = model_key(model_path)
    model = EmbeddingModel(model_path, key) if recognising else None
    likeness = EmbeddingModel(model_path, key)
    readers: dict[str, TextReader] = {}
    if tags is not None:
        tag_dir = root / "reader"
        tag_dir.mkdir(exist_ok=True)
        finder, lines, reader = write_reader_models(tag_dir, tags)
        readers["ear-tag"] = TextReader(
            ReaderConfig.model_validate(
                READER_RULES
                | {"finder": str(finder), "lines": str(lines), "reader": str(reader)}
            ),
            str(finder),
            str(lines),
            str(reader),
        )
    return Register(root / "individuals", model, likeness, config, readers=readers)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class _ScriptedProvider:
    name = "agrigate"

    def __init__(self) -> None:
        self._outs: list[tuple[datetime, str, str]] = []

    def add(self, at: datetime, kind: str, animal: str) -> None:
        mapped = "visitEnded" if kind == "left" else kind
        self._outs.append((at, animal, mapped))

    def named(self, _place: str, _after: datetime, _until: datetime) -> datetime | None:
        return None

    def serving(self, _place: str, _at: datetime) -> bool:
        return False

    def left(self, _place: str, after: datetime) -> list[tuple[datetime, str, str]]:
        return [out for out in self._outs if out[0] > after]


def _seed_two_day_gallery(reg: Register) -> dict[str, str]:
    ident = TrackIdentifier(reg)
    names: dict[str, str] = {}
    for day in (1, 2):
        base = datetime(2026, 10, day, 12, 0, 0)
        for sec in range(0, 6):
            ident.observe(
                SOURCE,
                _obs(
                    base + timedelta(seconds=sec),
                    [
                        (10 + day, "412", PLACES[0]),
                        (20 + day, "233", PLACES[1]),
                        (30 + day, "87", PLACES[2]),
                    ],
                ),
            )
        reg.flush()
        for tid, label in ((10 + day, "412"), (20 + day, "233"), (30 + day, "87")):
            ind = ident.identity(SOURCE, tid)
            assert ind is not None
            names[ind.sighting] = label
    (reg.directory / "names.json").write_text(
        NamesFile(names=names).model_dump_json(), encoding="utf-8"
    )
    known = reg.known()
    assert known.threshold is not None
    return names


def _unit(vec: list[float]) -> np.ndarray:
    arr = np.asarray([vec], dtype=np.float32)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)


def test_score_passage_vectors_statuses_and_modality_isolation():
    gal = Gallery.of(
        [
            NamedSighting("s1", "412", "2026-10-01", _unit([1, 0, 0, 0])),
            NamedSighting("s2", "233", "2026-10-01", _unit([0, 1, 0, 0])),
            NamedSighting("s3", "87", "2026-10-01", _unit([0, 0, 1, 0])),
        ]
    )
    empty = Gallery.of([])
    base = dict(
        event="passage",
        passage_id="a" * 32,
        at="2026-10-03T12:00:05",
        camera="1234567890ab",
        track_id=1,
        label="cow",
        source_kind="provider",
        by="agrigate",
        place="Robot 1",
        truth="412",
        sighting_id="b" * 32,
        later_vectors=(),
        colour_gallery=gal,
        colour_threshold=0.25,
        gray_gallery=None,
        gray_threshold=None,
        gray_stale=None,
        known_sightings=3,
        already_labelled=False,
        self_enrolled=False,
    )

    # 1. Colour scored & recognised.
    rec = score_passage_vectors(
        **base, monochrome=False, vectors=_unit([0.99, 0.05, 0, 0]), has_model=True
    )
    assert rec["status"] == "scored"
    assert rec["modality"] == "colour"
    assert rec["enrolled"] is True
    assert rec["recognised"] is True
    assert rec["predicted"] == "412"
    assert rec["crops"] == 1 and rec["later_crops"] == 0
    assert len(rec["candidates"]) == 3
    assert rec["candidates"][0][0] == "412"
    assert rec["top_margin"] >= rec["threshold"]

    # 2. Monochrome with no cached gray gallery NEVER falls back to colour.
    rec_ir = score_passage_vectors(
        **base, monochrome=True, vectors=_unit([0.99, 0.05, 0, 0]), has_model=True
    )
    assert rec_ir["status"] == "no_gray_gallery"
    assert rec_ir["modality"] == "monochrome"
    assert rec_ir["enrolled"] is None
    assert rec_ir["predicted"] is None
    assert rec_ir["candidates"] == []

    # 3. Monochrome with empty register reports empty_gallery (not no_gray_gallery).
    rec_ir_empty = score_passage_vectors(
        **(base | {"colour_gallery": empty, "known_sightings": 0}),
        monochrome=True,
        vectors=_unit([1, 0, 0, 0]),
        has_model=True,
    )
    assert rec_ir_empty["status"] == "empty_gallery"
    assert rec_ir_empty["enrolled"] is False

    # 4. No model reports no_model.
    rec_nm = score_passage_vectors(
        **base, monochrome=False, vectors=_unit([1, 0, 0, 0]), has_model=False
    )
    assert rec_nm["status"] == "no_model"
    assert rec_nm["predicted"] is None

    # 5. Zero-norm vectors report no_vectors.
    rec_zv = score_passage_vectors(
        **base,
        monochrome=False,
        vectors=np.zeros((2, 4), dtype=np.float32),
        has_model=True,
    )
    assert rec_zv["status"] == "no_vectors"

    # 6. Empty colour gallery reports empty_gallery.
    rec_eg = score_passage_vectors(
        **(base | {"colour_gallery": empty, "colour_threshold": None}),
        monochrome=False,
        vectors=_unit([1, 0, 0, 0]),
        has_model=True,
    )
    assert rec_eg["status"] == "empty_gallery"
    assert rec_eg["enrolled"] is False


def test_passage_log_rotation_queue_bounds_nan_rejection_and_io_resilience(
    tmp_path, caplog
):
    log = PassageLog(tmp_path, max_bytes=120, queue_max=2)

    # Queue bounds enforce drop counter and warning.
    assert log.try_acquire() is True
    assert log.try_acquire() is True
    with caplog.at_level(logging.WARNING):
        assert log.try_acquire() is False
    assert log.dropped == 1
    log.release()
    log.release()

    # Non-finite floats are rejected cleanly without writing corrupt JSONL.
    assert log.append({"v": 1, "bad": float("nan")}) is False
    assert log.append({"v": 1, "bad": float("inf")}) is False
    assert not log.path.exists()

    # Orphaned cancel/first_available without a written parent passage are skipped.
    assert log.append({"v": 1, "event": "cancel", "id": "0" * 32}) is False
    assert log.append({"v": 1, "event": "first_available", "id": "0" * 32}) is False
    assert not log.path.exists()

    # Rotation moves passages.jsonl to passages.jsonl.1 once size >= max_bytes.
    for i in range(6):
        assert log.append({"v": 1, "event": "passage", "id": f"{i:032d}", "n": i})
    assert (tmp_path / PASSAGE_FILE).exists()
    assert (tmp_path / PASSAGE_ROTATED).exists()
    current = _read_jsonl(tmp_path / PASSAGE_FILE)
    rotated = _read_jsonl(tmp_path / PASSAGE_ROTATED)
    assert current and rotated
    assert current[-1]["n"] == 5

    # OSError resilience: writing to a file path used as directory does not raise.
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x", encoding="utf-8")
    bad_log = PassageLog(blocker)
    with caplog.at_level(logging.WARNING):
        assert bad_log.append({"v": 1, "event": "passage", "id": "0" * 32}) is False


def test_provider_departure_causal_scoring_and_no_url_leak(tmp_path):
    reg = _register(tmp_path)
    _seed_two_day_gallery(reg)
    provider = _ScriptedProvider()
    place = ProviderPlace("Robot 1", provider, DEPARTURE, ROBOT_EXIT)
    ident = TrackIdentifier(reg, {SOURCE: [place]})
    day3 = datetime(2026, 10, 3, 12, 0, 0)

    # Cow 412 stands in view long enough to save (t=0..5), then leaves at t=6.
    for sec in range(0, 5):
        ident.observe(
            SOURCE, _obs(day3 + timedelta(seconds=sec), [(1, "412", PLACES[0])])
        )
    reg.flush()
    provider.add(day3 + timedelta(seconds=5), "left", "412")
    for sec in range(5, 9):
        ident.observe(
            SOURCE, _obs(day3 + timedelta(seconds=sec), [(1, "412", PLACES[0])])
        )

    # Unenrolled cow 15 also leaves after saving: must be enrolled=False.
    for sec in range(20, 25):
        ident.observe(
            SOURCE, _obs(day3 + timedelta(seconds=sec), [(2, "15", PLACES[0])])
        )
    reg.flush()
    provider.add(day3 + timedelta(seconds=25), "left", "15")
    for sec in range(25, 29):
        ident.observe(
            SOURCE, _obs(day3 + timedelta(seconds=sec), [(2, "15", PLACES[0])])
        )
    reg.close()

    raw_text = (reg.directory / PASSAGE_FILE).read_text(encoding="utf-8")
    assert "secret" not in raw_text and "rtsp://" not in raw_text
    rows = _read_jsonl(reg.directory / PASSAGE_FILE)
    assert len(rows) == 2

    r1, r2 = rows
    assert r1["event"] == "passage"
    assert r1["camera"] == camera_id(SOURCE)
    assert r1["source_kind"] == "provider"
    assert r1["by"] == "agrigate"
    assert r1["place"] == "Robot 1"
    assert r1["truth"] == "412"
    assert r1["status"] == "scored"
    assert r1["modality"] == "colour"
    assert r1["enrolled"] is True
    assert r1["recognised"] is True
    assert r1["predicted"] == "412"
    assert r1["already_labelled"] is False
    assert r1["self_enrolled"] is False

    assert r2["event"] == "passage"
    assert r2["truth"] == "15"
    assert r2["status"] == "scored"
    assert r2["enrolled"] is False
    assert r2["already_labelled"] is False
    assert r2["self_enrolled"] is False


def test_early_departure_emits_no_vectors_then_linked_first_available(tmp_path):
    reg = _register(tmp_path)
    _seed_two_day_gallery(reg)
    provider = _ScriptedProvider()
    place = ProviderPlace("Robot 1", provider, DEPARTURE, ROBOT_EXIT)
    ident = TrackIdentifier(reg, {SOURCE: [place]})
    day3 = datetime(2026, 10, 3, 12, 0, 0)

    # Robot lets 412 out at t=0; track appears over exit at t=0..2 (before SETTLED=4s)
    # so departure fires at t=2 with no sighting yet, then saves at t=4.
    provider.add(day3, "left", "412")
    for sec in range(0, 6):
        ident.observe(
            SOURCE, _obs(day3 + timedelta(seconds=sec), [(1, "412", PLACES[0])])
        )
    reg.close()

    rows = _read_jsonl(reg.directory / PASSAGE_FILE)
    assert [r["event"] for r in rows] == ["passage", "first_available"]
    p, fa = rows
    assert p["id"] == fa["id"]
    assert p["status"] == "no_vectors"
    assert p["sighting"] is None
    assert fa["status"] == "scored"
    assert fa["passage_at"] == p["at"]
    assert fa["sighting"] is not None
    assert fa["enrolled"] is True
    assert fa["recognised"] is True
    assert fa["predicted"] == "412"
    assert fa["self_enrolled"] is False


def test_repeat_refusal_cancel_follows_handover_without_extra_passage(tmp_path):
    reg = _register(tmp_path)
    _seed_two_day_gallery(reg)
    provider = _ScriptedProvider()
    place = ProviderPlace("Robot 1", provider, DEPARTURE, ROBOT_EXIT)
    ident = TrackIdentifier(reg, {SOURCE: [place]})
    day3 = datetime(2026, 10, 3, 12, 0, 0)

    # Refused 412 leaves over exit and saves, then walks off exit and hands over to track 2.
    provider.add(day3, "refused", "412")
    for sec in range(0, 6):
        ident.observe(
            SOURCE, _obs(day3 + timedelta(seconds=sec), [(1, "412", PLACES[0])])
        )
    reg.flush()
    # Walk away from exit so `_take_over` is allowed (not over exit).
    ident.observe(SOURCE, _obs(day3 + timedelta(seconds=6), [(1, "412", PLACES[1])]))
    ident.observe(SOURCE, _obs(day3 + timedelta(seconds=7), [(2, "412", PLACES[1])]))
    reg.flush()
    # Repeat refusal cancels the handed-over track.
    provider.add(day3 + timedelta(seconds=10), "refused", "412")
    ident.observe(SOURCE, _obs(day3 + timedelta(seconds=11), [(2, "412", PLACES[1])]))
    reg.close()

    rows = _read_jsonl(reg.directory / PASSAGE_FILE)
    events = [r["event"] for r in rows]
    assert events.count("passage") == 1
    assert "cancel" in events
    p = next(r for r in rows if r["event"] == "passage")
    c = next(r for r in rows if r["event"] == "cancel")
    assert c["id"] == p["id"]
    assert c["reason"] == "repeat_refusal"
    assert c["by"] == "agrigate"
    assert c["at"] == (day3 + timedelta(seconds=11)).isoformat()


def test_ocr_reader_logs_once_on_agreement_and_flags_manual_self_enrol(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    reg = _register(tmp_path, tags="5359")
    _seed_two_day_gallery(reg)
    ident = TrackIdentifier(reg)
    day3 = datetime(2026, 10, 3, 12, 0, 0)
    large_box = (60, 40, 260, 200)

    def tagged(sec: int, track_id: int, coat: str) -> Observation:
        obs = _obs(day3 + timedelta(seconds=sec), [(track_id, coat, large_box)])
        obs.image[80:140, 110:170] = (255, 255, 255)
        return obs

    # Watch track 1 over 12 seconds: OCR reads 5359 repeatedly -> logs ONCE.
    for sec in range(0, 13):
        ident.observe(SOURCE, tagged(sec, 1, "412"))
        reg.flush()
    rows = _read_jsonl(reg.directory / PASSAGE_FILE)
    assert len(rows) == 1
    r = rows[0]
    assert r["event"] == "passage"
    assert r["source_kind"] == "reader"
    assert r["by"] == "ear-tag"
    assert r["place"] is None
    assert r["truth"] == "5359"
    assert r["status"] == "scored"
    assert r["enrolled"] is False
    assert r["already_labelled"] is False
    assert r["self_enrolled"] is False

    # Track 2: save, manually name it BEFORE OCR agreement -> manual naming emits
    # nothing, then OCR agreement flags already_labelled=True and self_enrolled=True.
    for sec in range(30, 35):
        ident.observe(
            SOURCE, _obs(day3 + timedelta(seconds=sec), [(2, "233", large_box)])
        )
    reg.flush()
    ind2 = ident.identity(SOURCE, 2)
    assert ind2 is not None
    existing_names = NamesFile.model_validate_json(
        (reg.directory / "names.json").read_bytes()
    ).names
    existing_names[ind2.sighting] = "233"
    (reg.directory / "names.json").write_text(
        NamesFile(names=existing_names).model_dump_json(), encoding="utf-8"
    )
    reg.known()
    ident.identity(SOURCE, 2)
    reg.flush()
    assert len(_read_jsonl(reg.directory / PASSAGE_FILE)) == 1
    for sec in range(36, 44):
        ident.observe(SOURCE, tagged(sec, 2, "233"))
        reg.flush()
    rows2 = _read_jsonl(reg.directory / PASSAGE_FILE)
    assert len(rows2) == 2
    assert rows2[1]["source_kind"] == "reader"
    assert rows2[1]["already_labelled"] is True
    assert rows2[1]["self_enrolled"] is True
    reg.close()


def test_monochrome_departure_and_cold_start_day2_reload(tmp_path):
    reg1 = _register(tmp_path)
    _seed_two_day_gallery(reg1)
    reg1.close()

    # Fresh Register on existing Day 1-2 folder (never calling known() first):
    # first monochrome departure must see populated known_sightings and NEVER
    # fall back to colour gallery (reports no_gray_gallery until gray is built).
    reg2 = _register(tmp_path)
    provider = _ScriptedProvider()
    place = ProviderPlace("Robot 1", provider, DEPARTURE, ROBOT_EXIT)
    ident2 = TrackIdentifier(reg2, {SOURCE: [place]})
    night = datetime(2026, 10, 3, 22, 0, 0)

    for sec in range(0, 5):
        ident2.observe(
            SOURCE,
            _obs(
                night + timedelta(seconds=sec), [(1, "412", PLACES[0])], monochrome=True
            ),
        )
    reg2.flush()
    provider.add(night + timedelta(seconds=5), "left", "412")
    for sec in range(5, 9):
        ident2.observe(
            SOURCE,
            _obs(
                night + timedelta(seconds=sec), [(1, "412", PLACES[0])], monochrome=True
            ),
        )
    reg2.flush()

    # Also test a colour departure on a fresh Register after frame-0 seen sync loads disk.
    reg3 = _register(tmp_path)
    provider3 = _ScriptedProvider()
    place3 = ProviderPlace("Robot 1", provider3, DEPARTURE, ROBOT_EXIT)
    ident3 = TrackIdentifier(reg3, {SOURCE: [place3]})
    day4 = datetime(2026, 10, 4, 12, 0, 0)
    for sec in range(0, 5):
        ident3.observe(
            SOURCE, _obs(day4 + timedelta(seconds=sec), [(1, "412", PLACES[0])])
        )
    reg3.flush()
    provider3.add(day4 + timedelta(seconds=5), "left", "412")
    for sec in range(5, 9):
        ident3.observe(
            SOURCE, _obs(day4 + timedelta(seconds=sec), [(1, "412", PLACES[0])])
        )
    reg3.close()
    reg2.close()

    rows = _read_jsonl(tmp_path / "individuals" / PASSAGE_FILE)
    assert len(rows) == 2
    r_night, r_day = rows
    assert r_night["modality"] == "monochrome"
    assert r_night["gallery_sightings"] >= 6
    assert r_night["status"] in ("no_gray_gallery", "scored")
    if r_night["status"] == "no_gray_gallery":
        assert r_night["enrolled"] is None
    assert r_day["modality"] == "colour"
    assert r_day["status"] == "scored"
    assert r_day["enrolled"] is True
    assert r_day["recognised"] is True
    assert r_day["predicted"] == "412"


def test_cancel_passage_record_schema():
    rec = cancel_passage_record(
        passage_id="f" * 32,
        at="2026-10-03T12:00:10",
        camera="abcdef123456",
        track_id=7,
        by="agrigate",
    )
    assert rec == {
        "v": 1,
        "event": "cancel",
        "id": "f" * 32,
        "at": "2026-10-03T12:00:10",
        "camera": "abcdef123456",
        "track_id": 7,
        "by": "agrigate",
        "reason": "repeat_refusal",
    }


def test_loaded_empty_gallery_does_not_leak_post_departure_enrolment(tmp_path):
    from threading import Event

    reg = _register(tmp_path)
    # Inspect empty disk once so the register is loaded-empty (not unloaded).
    assert reg.known().names == {}
    provider = _ScriptedProvider()
    place = ProviderPlace("Robot 1", provider, DEPARTURE, ROBOT_EXIT)
    ident = TrackIdentifier(reg, {SOURCE: [place]})
    day = datetime(2026, 10, 3, 12, 0, 0)

    # Pause `_work` before early departure so a post-departure name lands on disk
    # before the passage and `first_available` jobs execute.
    gate = Event()
    entered = Event()

    def pause() -> None:
        entered.set()
        gate.wait(timeout=5)

    reg.submit(pause)
    assert entered.wait(timeout=5)

    provider.add(day, "left", "412")
    for sec in range(0, 6):
        ident.observe(
            SOURCE, _obs(day + timedelta(seconds=sec), [(1, "412", PLACES[0])])
        )

    # Write a brand-new sighting and name after departure while worker is paused.
    late_sid = "a" * 32
    late_dir = reg.sightings / late_sid
    late_dir.mkdir(parents=True)
    (late_dir / "sighting.json").write_text(
        json.dumps(
            {
                "version": 1,
                "id": late_sid,
                "camera": camera_id(SOURCE),
                "label": "cow",
                "track": 99,
                "seen": (day - timedelta(days=1)).isoformat(),
                "crops": 1,
            }
        ),
        encoding="utf-8",
    )
    assert reg.model is not None
    crop = np.full((60, 60, 3), COATS["412"], np.uint8)
    np.save(late_dir / f"vectors-{reg.model.key}.npy", reg.model.embed([crop]))
    (reg.directory / "names.json").write_text(
        NamesFile(names={late_sid: "412"}).model_dump_json(), encoding="utf-8"
    )

    gate.set()
    reg.close()

    rows = _read_jsonl(reg.directory / PASSAGE_FILE)
    assert [r["event"] for r in rows] == ["passage", "first_available"]
    p, fa = rows
    assert p["status"] == "no_vectors"
    assert fa["id"] == p["id"]
    assert fa["status"] == "empty_gallery"
    assert fa["gallery_individuals"] == 0
    assert fa["enrolled"] is False


def test_repeat_refusal_cancels_passage_even_after_conflicting_ocr(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    reg = _register(tmp_path, tags="5359")
    _seed_two_day_gallery(reg)
    provider = _ScriptedProvider()
    large_box = (60, 40, 260, 200)
    center_exit = (160 / 320, 120 / 240)
    place = ProviderPlace("Robot 1", provider, DEPARTURE, center_exit)
    ident = TrackIdentifier(reg, {SOURCE: [place]})
    day = datetime(2026, 10, 3, 12, 0, 0)

    def tagged(sec: int) -> Observation:
        obs = _obs(day + timedelta(seconds=sec), [(1, "412", large_box)])
        obs.image[80:140, 110:170] = (255, 255, 255)
        return obs

    # Refusal names track 1 as 412 at t=2, then OCR overrides to conflicting 5359.
    provider.add(day, "refused", "412")
    for sec in range(0, 11):
        ident.observe(SOURCE, tagged(sec))
        reg.flush()
    assert ident.identity(SOURCE, 1).name == "5359"  # type: ignore[union-attr]

    # Repeat refusal of 412 must still emit a cancel for the original 412 passage.
    provider.add(day + timedelta(seconds=12), "refused", "412")
    ident.observe(SOURCE, tagged(13))
    reg.close()

    rows = _read_jsonl(reg.directory / PASSAGE_FILE)
    p_agrigate = [r for r in rows if r["event"] == "passage" and r["by"] == "agrigate"]
    cancels = [r for r in rows if r["event"] == "cancel"]
    assert len(p_agrigate) == 1
    assert len(cancels) == 1
    assert cancels[0]["id"] == p_agrigate[0]["id"]


def test_no_orphan_first_available_on_queue_drop_io_error_or_no_model(
    tmp_path, monkeypatch
):
    day = datetime(2026, 10, 3, 12, 0, 0)

    # 1. Queue full drops early passage -> no orphan first_available when sighting saves.
    d1 = tmp_path / "qfull"
    d1.mkdir()
    reg1 = _register(d1)
    _seed_two_day_gallery(reg1)
    reg1.passages.queue_max = 0
    prov1 = _ScriptedProvider()
    ident1 = TrackIdentifier(
        reg1, {SOURCE: [ProviderPlace("Robot 1", prov1, DEPARTURE, ROBOT_EXIT)]}
    )
    prov1.add(day, "left", "412")
    for sec in range(0, 6):
        ident1.observe(
            SOURCE, _obs(day + timedelta(seconds=sec), [(1, "412", PLACES[0])])
        )
    reg1.close()
    assert _read_jsonl(reg1.directory / PASSAGE_FILE) == []

    # 2. Transient append failure drops parent -> no orphan first_available later.
    d2 = tmp_path / "ioerr"
    d2.mkdir()
    reg2 = _register(d2)
    _seed_two_day_gallery(reg2)
    prov2 = _ScriptedProvider()
    ident2 = TrackIdentifier(
        reg2, {SOURCE: [ProviderPlace("Robot 1", prov2, DEPARTURE, ROBOT_EXIT)]}
    )
    orig_append = reg2.passages.append
    calls = {"n": 0}

    def fail_first(record):
        calls["n"] += 1
        if calls["n"] == 1:
            return False
        return orig_append(record)

    monkeypatch.setattr(reg2.passages, "append", fail_first)
    prov2.add(day, "left", "412")
    for sec in range(0, 6):
        ident2.observe(
            SOURCE, _obs(day + timedelta(seconds=sec), [(1, "412", PLACES[0])])
        )
    reg2.close()
    assert _read_jsonl(reg2.directory / PASSAGE_FILE) == []

    # 3. Without a recognition model, early departure emits one no_model passage only.
    d3 = tmp_path / "nomodel"
    d3.mkdir()
    reg3 = _register(d3, recognising=False)
    prov3 = _ScriptedProvider()
    ident3 = TrackIdentifier(
        reg3, {SOURCE: [ProviderPlace("Robot 1", prov3, DEPARTURE, ROBOT_EXIT)]}
    )
    prov3.add(day, "left", "412")
    for sec in range(0, 6):
        ident3.observe(
            SOURCE, _obs(day + timedelta(seconds=sec), [(1, "412", PLACES[0])])
        )
    reg3.close()
    rows3 = _read_jsonl(reg3.directory / PASSAGE_FILE)
    assert len(rows3) == 1
    assert rows3[0]["event"] == "passage"
    assert rows3[0]["status"] == "no_model"


def test_no_orphan_cancel_after_parent_append_failure(tmp_path, monkeypatch):
    day = datetime(2026, 10, 3, 12, 0, 0)
    reg4 = _register(tmp_path)
    _seed_two_day_gallery(reg4)
    prov4 = _ScriptedProvider()
    ident4 = TrackIdentifier(
        reg4, {SOURCE: [ProviderPlace("Robot 1", prov4, DEPARTURE, ROBOT_EXIT)]}
    )
    orig_append4 = reg4.passages.append
    seen_calls = {"n": 0}

    def fail_parent_then_recover(record):
        seen_calls["n"] += 1
        if seen_calls["n"] == 1:
            return False
        return orig_append4(record)

    monkeypatch.setattr(reg4.passages, "append", fail_parent_then_recover)
    prov4.add(day, "refused", "412")
    for sec in range(0, 6):
        ident4.observe(
            SOURCE, _obs(day + timedelta(seconds=sec), [(1, "412", PLACES[0])])
        )
    prov4.add(day + timedelta(seconds=8), "refused", "412")
    ident4.observe(SOURCE, _obs(day + timedelta(seconds=9), [(1, "412", PLACES[0])]))
    reg4.close()
    assert _read_jsonl(reg4.directory / PASSAGE_FILE) == []


def test_score_passage_vectors_requires_positive_similarity_for_recognition():
    # Two orthogonal gallery cows; query vector points away from both so
    # adjusted similarities are both negative while margin is positive.
    a = np.asarray([[1.0, 0.0, 0.0]], np.float32)
    b = np.asarray([[0.0, 1.0, 0.0]], np.float32)
    gallery = Gallery.of(
        [
            NamedSighting("1" * 32, "412", "2026-10-01", a),
            NamedSighting("2" * 32, "233", "2026-10-01", b),
        ],
        centre=np.zeros(3, np.float32),
    )
    query = np.asarray([[-0.2, -0.9, 0.0]], np.float32)
    query /= np.linalg.norm(query)
    rec = score_passage_vectors(
        event="passage",
        passage_id="e" * 32,
        at="2026-10-03T12:00:00",
        camera="abcdef123456",
        track_id=1,
        label="cow",
        source_kind="provider",
        by="agrigate",
        place="Robot 1",
        truth="999",
        sighting_id="f" * 32,
        monochrome=False,
        vectors=query,
        later_vectors=(),
        has_model=True,
        colour_gallery=gallery,
        colour_threshold=0.05,
        gray_gallery=None,
        gray_threshold=None,
        gray_stale=None,
        known_sightings=2,
        already_labelled=False,
        self_enrolled=False,
    )
    assert rec["status"] == "scored"
    assert rec["top_sim"] < 0.0
    assert rec["top_margin"] > 0.05
    assert rec["recognised"] is False
    assert rec["predicted"] is None
