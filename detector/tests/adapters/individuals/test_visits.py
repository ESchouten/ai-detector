"""Tests for followed visits, provider departures, refusal cancellation, and handover."""

import json
from dataclasses import replace
from datetime import datetime, timedelta
from threading import Event

import cv2
import numpy as np

from aidetector.adapters.individuals import crops as crops_module
from aidetector.adapters.individuals import register as register_module
from aidetector.adapters.individuals import tracking as tracking_module
from aidetector.adapters.individuals import visits as visits_module
from aidetector.adapters.individuals.exits import ExitFinder
from aidetector.adapters.individuals.floors import Floors
from aidetector.adapters.individuals.places import ProviderPlace
from aidetector.adapters.individuals.records import (
    Finding,
    Floor,
    Given,
    NamesFile,
    ProvidedFile,
    SightingRecord,
)
from aidetector.adapters.individuals.tracking import (
    TrackIdentifier,
)
from aidetector.application.ports import camera_id, source_key
from aidetector.configuration import (
    CamerasConfig,
    DepartureConfig,
    FindingConfig,
)
from aidetector.domain.models import BoundingBox, Observation
from tests.adapters.individuals.helpers import (
    BARN,
    COATS,
    DEPARTURE,
    FADED,
    PLACES,
    SOURCE,
    TURNED,
    _done_sighting,
    _exit_observation,
    _observe_span,
    event,
    name,
    observation,
    outlined,
    provided,
    register_of,
    visit,
    watch,
    watch_tagged,
)
from tests.support.individuals import cow

# A milking robot's exit point inside PLACES[0] (also inside its left half).
ROBOT_EXIT = (0.14, 0.29)


class Robot:
    """An identity provider that lets out, one day at a time, who it was told."""

    name = "robot"

    def __init__(self, *names):
        self._names = list(names)
        self._outs: list[tuple[datetime, str, str]] = []
        self._days: set[int] = set()

    def _ensure(self, when: datetime) -> None:
        if when.day not in self._days and self._names:
            self._days.add(when.day)
            self._outs.append(
                (
                    when.replace(hour=12, minute=0, second=4),
                    self._names.pop(0),
                    "visitEnded",
                )
            )

    def named(self, place, after, until):
        return None

    def serving(self, place, at):
        self._ensure(at)
        return False

    def left(self, place, after):
        return [out for out in self._outs if out[0] > after]


def at_robot(register, *names):
    return TrackIdentifier(
        register,
        {SOURCE: [ProviderPlace("Robot 1", Robot(*names), DEPARTURE, ROBOT_EXIT)]},
    )


def test_how_a_places_naming_goes_is_written_before_anything_else_is_kept(tmp_path):
    register = register_of(tmp_path)
    identifier = at_robot(register)
    identifier.observe(SOURCE, observation(1, 0, []))
    register.flush()

    assert json.loads((register.directory / "places.json").read_text())["places"] == {
        SOURCE: {"Robot 1": {"left": 0, "named": 0}}
    }


class Gate(Robot):
    """A provider whose Robot 1 lets 412 out ten seconds into the first day
    and identifies the next two seconds later."""

    out = datetime(2026, 10, 1, 12, 0, 10)

    def left(self, place, after):
        return [(self.out, "412", "visitEnded")] if after < self.out else []

    def identified(self, place, after):
        following = self.out + timedelta(seconds=2)
        return following if after < following else None


def test_what_a_place_counts_to_find_its_exit_is_kept_for_the_next_run(tmp_path):
    register = register_of(tmp_path)
    assert register.findings() == {}
    finding = FindingConfig(**cow()["providers"]["finding"])
    gate = Gate()
    finder = ExitFinder("Robot 1", gate, finding, DEPARTURE.early_max)
    places = [ProviderPlace("Robot 1", gate, DEPARTURE, None, finder)]
    identifier = TrackIdentifier(register, {SOURCE: places})
    # She is first seen a second after the place let her out. What the place
    # counted is kept once it cannot say any more about her.
    for second in range(45):
        cows = [(1, "412", PLACES[1])] if second > 10 else []
        identifier.observe(SOURCE, observation(1, second, cows))
    register.flush()
    kept = register.findings()[SOURCE]["Robot 1"]
    # The cell she was first seen in and the eight around it.
    assert (kept.windows, sum(kept.hits), kept.exit) == (1, 9, None)

    # Only that place's is written, over the file as it is: a person may
    # have had another place's taken out to have it found again.
    register.keep_finding(SOURCE, "Robot 2", Finding(exit=(0.5, 0.4)))
    path = register.directory / "exits.json"
    file = json.loads(path.read_text())
    del file["exits"][SOURCE]["Robot 1"]
    path.write_text(json.dumps(file))
    register.keep_finding("rtsp://other.invalid/stream", "Robot 1", kept)
    assert {source: list(places) for source, places in register.findings().items()} == {
        SOURCE: ["Robot 2"],
        "rtsp://other.invalid/stream": ["Robot 1"],
    }
    assert register.findings()[SOURCE]["Robot 2"].exit == (0.5, 0.4)

    # A file that is not understood is counted anew.
    path.write_text("{")
    assert register.findings() == {}


OTHER = "rtsp://other.invalid/stream"


def walkway():
    rules = CamerasConfig(**cow()["providers"]["cameras"])
    cells = [10 * rules.columns + column for column in range(3, 28)]
    steps = [20 if cell in cells else 0 for cell in range(rules.columns * rules.rows)]
    return Floor(
        columns=rules.columns,
        rows=rules.rows,
        first=steps,
        second=steps,
        together=[(cell, cell, 20) for cell in cells],
    )


def shared_cameras(register):
    register.keep_floors([(source_key(SOURCE), source_key(OTHER), walkway())])
    return Floors(CamerasConfig(**cow()["providers"]["cameras"]), register.floors())


def test_a_track_takes_the_name_its_individual_has_on_another_camera(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path)
    assert register.floors() == {}
    floor = walkway()
    identifier = TrackIdentifier(
        register,
        {SOURCE: [ProviderPlace("Robot 1", Robot("412"), DEPARTURE, ROBOT_EXIT)]},
        floors=shared_cameras(register),
    )
    identifier.observe(SOURCE, observation(1, 0, []))
    identifier.observe(SOURCE, _exit_observation(1, 4, [(1, "412", PLACES[0])]))
    identifier.observe(OTHER, observation(1, 4, []))
    for second in range(5, 15):
        box = (100 + 16 * (second - 5), 40, 160 + 16 * (second - 5), 100)
        identifier.observe(SOURCE, observation(1, second, [(1, "412", box)]))
        identifier.observe(OTHER, observation(1, second, [(9, TURNED, box)]))
    for second in range(15, 27):
        identifier.observe(SOURCE, observation(1, second, []))
        identifier.observe(OTHER, observation(1, second, []))
    register.flush()

    # Her track on the other camera shows the robot's name for her, and her
    # pictures from both cameras are kept under it, as the robot's.
    live = identifier.identity(OTHER, 9)
    assert live is not None and (live.name, live.recognised) == ("412", True)
    kept = provided(register)
    assert set(kept.values()) == {"412"}
    cameras = {
        SightingRecord.model_validate_json(
            (register.sightings / sighting / "sighting.json").read_text()
        ).camera
        for sighting in kept
    }
    assert cameras == {camera_id(SOURCE), camera_id(OTHER)}

    # What is counted of the floor is kept now and then, for the next run:
    # her steps are in it.
    later = replace(observation(1, 0, []), date=datetime(2026, 10, 1, 12, 2))
    identifier.observe(SOURCE, later)
    register.flush()
    snapshots = json.loads((register.directory / "seen.json").read_text())["cameras"]
    assert snapshots[camera_id(SOURCE)]["overlaps"] == {camera_id(OTHER): True}
    assert snapshots[camera_id(OTHER)]["overlaps"] == {camera_id(SOURCE): True}
    counted = register.floors()[source_key(SOURCE)][source_key(OTHER)]
    assert sum(counted.first) > sum(floor.first)
    assert sum(count for _, _, count in counted.together) > 20 * len(floor.together)

    # Only those two cameras' is written, over the file as it is, and a file
    # that is not understood is counted anew.

    third = source_key("rtsp://third.invalid/stream")
    register.keep_floors([(source_key(OTHER), third, floor)])
    assert {first: list(second) for first, second in register.floors().items()} == {
        source_key(SOURCE): [source_key(OTHER)],
        source_key(OTHER): [third],
    }
    path = register.directory / "floors.json"
    assert "rtsp://" not in path.read_text()
    path.write_text("{")
    assert register.floors() == {}
    register.close()


def test_person_name_follows_a_walk_and_its_removal_with_no_recognition_model(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path, recognising=False)
    identifier = TrackIdentifier(register, floors=shared_cameras(register))
    for second in range(6):
        for camera in (SOURCE, OTHER):
            identifier.observe(camera, observation(1, second, [(1, "412", PLACES[1])]))
    register.flush()
    sighting = identifier.identity(SOURCE, 1).sighting
    name(register, {sighting: "412"})
    assert identifier.identity(SOURCE, 1).name == "412"
    for second in range(6, 10):
        left = 100 + 16 * (second - 5)
        box = (left, 40, left + 60, 100)
        for camera in (SOURCE, OTHER):
            identifier.observe(camera, observation(1, second, [(1, "412", box)]))
    register.flush()
    assert identifier.identity(OTHER, 1).name == "412"
    name(register, {})
    assert identifier.identity(SOURCE, 1).name is None
    assert identifier.identity(OTHER, 1).name is None
    identifier.close()
    register.flush()
    # Less than a minute of walking is still saved when monitoring stops.
    assert sum(register.floors()[source_key(SOURCE)][source_key(OTHER)].first) > sum(
        walkway().first
    )
    register.close()


def test_a_shared_name_cannot_be_relayed_and_a_local_correction_stands(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path, recognising=False)
    third = "rtsp://third.invalid/stream"
    # Two neighbouring views overlap. The end cameras have no common floor.
    register.keep_floors([(source_key(OTHER), source_key(third), walkway())])
    identifier = TrackIdentifier(register, floors=shared_cameras(register))
    for second in range(6):
        for camera in (SOURCE, OTHER, third):
            identifier.observe(camera, observation(1, second, [(1, "412", PLACES[1])]))
    register.flush()
    first = identifier.identity(SOURCE, 1).sighting
    middle = identifier.identity(OTHER, 1).sighting
    name(register, {first: "412"})
    assert identifier.identity(SOURCE, 1).name == "412"
    for second in range(6, 14):
        left = 100 + 16 * (second - 5)
        box = (left, 40, left + 60, 100)
        for camera in (SOURCE, OTHER, third):
            identifier.observe(camera, observation(1, second, [(1, "412", box)]))
    register.flush()
    assert identifier.identity(OTHER, 1).name == "412"
    assert identifier.identity(third, 1).name is None

    # A direct correction on the middle camera supersedes the copy, even
    # when the person later removes the original name on the first camera.
    name(register, {first: "412", middle: "233"})
    assert identifier.identity(OTHER, 1).name == "233"
    name(register, {middle: "233"})
    assert identifier.identity(SOURCE, 1).name is None
    assert identifier.identity(OTHER, 1).name == "233"
    identifier.close()
    register.close()


def test_a_track_that_leaves_a_providers_place_is_kept_under_the_providers_name(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path)
    identifier = at_robot(register, "412", "412")
    visit(identifier, 1, 1, "412")

    [(sighting, given)] = provided(register).items()
    assert given == "412"
    record = SightingRecord.model_validate_json(
        (register.sightings / sighting / "sighting.json").read_text()
    )
    # Her pictures since she left, a second after she was last inside: one,
    # as she stands still.
    assert (record.seen, record.track, record.crops) == ("2026-10-01T12:00:06", 1, 1)
    assert not (register.directory / "names.json").exists()
    assert register.known().names == {sighting: "412"}
    # The web application reads that the one the place let out got her name.
    assert json.loads((register.directory / "places.json").read_text())["places"] == {
        SOURCE: {"Robot 1": {"left": 1, "named": 1}}
    }

    # The track she left as shows the name at once, also in its events.
    live = identifier.identity(SOURCE, 1)
    assert live is not None and live.sighting != sighting
    assert (live.name, live.recognised) == ("412", True)

    # Another day she is suggested: one named individual sets no threshold yet.
    watch(identifier, 6, [(7, "412", PLACES[2])])
    register.flush()
    later = identifier.identity(SOURCE, 7)
    assert later is not None
    assert ([c.name for c in later.candidates], later.name) == (["412"], None)
    # Green stands in for another side of her.
    visit(identifier, 2, 2, "233")
    assert register.known().threshold is None
    assert len(register.known().gallery.vectors) == 2


def test_a_person_can_rename_a_providers_sighting_or_take_its_name_off(tmp_path):
    register = register_of(tmp_path)
    identifier = at_robot(register, "412", "233")
    visit(identifier, 1, 1, "412")
    visit(identifier, 2, 2, "233")
    first, second = provided(register)

    name(register, {first: "87"})
    assert register.known().names == {first: "87", second: "233"}
    assert register.known().provided == {second}

    (register.directory / "names.json").write_text(
        json.dumps({"version": 1, "names": {}, "unnamed": [second]}), encoding="utf-8"
    )
    assert register.known().names == {first: "412"}
    # Without a name it stays during grace and is cleaned up afterwards.
    register.tidy()
    assert (register.sightings / second).is_dir()


def test_every_sighting_kept_under_a_name_is_compared_against(tmp_path):
    register = register_of(tmp_path)
    identifier = at_robot(register, *["412"] * 4, "233")
    # Each time 412 shows another look, which another colour stands in for.
    for day, look in enumerate(COATS, 1):
        visit(identifier, day, day, look)
    visit(identifier, 5, 5, "412")

    kept = provided(register)
    assert list(kept.values()) == ["412", "412", "412", "412", "233"]
    # However many looks a name has, none is left out.
    gallery = register.known().gallery
    assert gallery.names == ("233", "412")
    assert len(gallery.vectors) == len(kept)
    assert list(np.diff(gallery.offsets)) == [1, 4]


def leave(identifier, day, track, coats, boxes, half=False):
    """A cow steps over the robot's exit at second 4 and is then a second in
    each of `boxes`, with each of `coats` in turn, or with the one; then
    nobody is seen for a while. With `half` her outline is her box's left
    half."""
    if isinstance(coats, str):
        coats = [coats] * len(boxes)
    identifier.observe(SOURCE, observation(day, 0, []))
    identifier.observe(
        SOURCE, _exit_observation(day, 4, [(track, coats[0], PLACES[0])], half=half)
    )
    for offset, (coat, box) in enumerate(zip(coats, boxes, strict=True), start=5):
        identifier.observe(
            SOURCE, _exit_observation(day, offset, [(track, coat, box)], half=half)
        )
    for second in range(5 + len(boxes), 17 + len(boxes)):
        identifier.observe(SOURCE, observation(day, second, [], half=half))
    identifier.register.flush()


def walking(*steps):
    """PLACES[1], moved to the right by each of `steps` in pixels."""
    x1, y1, x2, y2 = PLACES[1]
    return [(x1 + step, y1, x2 + step, y2) for step in steps]


def records(register):
    return [
        SightingRecord.model_validate_json(
            (register.sightings / sighting / "sighting.json").read_text()
        )
        for sighting in provided(register)
    ]


def test_of_a_followed_track_the_pictures_that_differ_are_kept_while_they_show_it(
    tmp_path,
):
    register = register_of(tmp_path)
    identifier = at_robot(register, "412")
    # She has her name a second after she left, and a picture is taken every
    # second from then on. She stands and turns, and shows her other side,
    # which is still like her. Then the tracker goes on with her neighbour,
    # who is green and nothing like her.
    looks = ["412", "412", "412", "412", TURNED, TURNED, "412", "233", "233"]
    leave(identifier, 1, 1, looks, walking(*[0] * 9))

    # Her side and her other side, each once, and nothing of the neighbour.
    [record] = records(register)
    assert record.crops == 2


def test_what_is_kept_is_compared_as_the_likeness_model_sees_it(tmp_path):
    register = register_of(tmp_path)
    identifier = at_robot(register, "412", "412")
    # Her box is wider than it is high.
    x1, y1, x2, y2 = PLACES[1]
    steps = [(x1 + step, y1, x2 + step + 20, y2) for step in (0, 24, 48, 72)]
    leave(identifier, 1, 1, "412", steps, half=True)

    # Her sighting has the embeddings of the model that recognises.
    [record] = records(register)
    folder = register.sightings / record.id
    recognising = f"vectors-{register.model.key}.npy"
    assert [path.name for path in folder.glob("*.npy")] == [recognising]

    # Her next visit is compared against it as the likeness model sees it,
    # which is kept apart, by that model and the size of its pictures.
    leave(identifier, 2, 2, "412", steps, half=True)
    likeness = f"likeness-{register.likeness.key}.npy"
    assert register.likeness.key.endswith("-224")
    assert sorted(path.name for path in folder.glob("*.npy")) == [likeness, recognising]

    # That model is shown the picture grey outside her outline, as the other
    # models are, and in a grey square instead of stretched to one.
    picture = cv2.imread(str(folder / "crop-1.jpg"))
    assert picture.shape == (60, 80, 3)
    whole = np.full((80, 80, 3), 127, np.uint8)
    whole[10:70] = picture
    square = whole.copy()
    square[:, 40:] = 127
    seen = register.likeness.embed([square])
    assert np.allclose(np.load(folder / likeness), seen, atol=1e-4)
    for other in (whole, square[10:70]):
        assert not np.allclose(seen, register.likeness.embed([other]), atol=1e-2)


def test_a_picture_is_kept_when_it_is_unlike_those_of_its_name(tmp_path):
    register = register_of(tmp_path)
    identifier = at_robot(register, *["412"] * 5, "233")
    steps = walking(0, 24, 48, 72)

    def kept():
        return [record.crops for record in records(register)]

    # She walks on and looks the same all the way: one picture says it all.
    leave(identifier, 1, 1, "412", steps)
    assert kept() == [1]
    # Another day she shows nothing new, so nothing more is kept of her.
    leave(identifier, 2, 2, "412", steps)
    assert kept() == [1]
    # Green stands in for her other side, and blue for her in another light:
    # each is kept once, however long ago the pictures like it were.
    leave(identifier, 3, 3, "233", steps)
    leave(identifier, 4, 4, "87", steps)
    leave(identifier, 5, 5, "233", steps)
    assert kept() == [1, 1, 1]
    # What is kept under another name does not count.
    leave(identifier, 6, 6, "412", steps)
    assert list(provided(register).values()) == ["412", "412", "412", "233"]


def test_a_followed_track_that_stands_still_is_followed_on(tmp_path):
    register = register_of(tmp_path)
    identifier = at_robot(register, "412")
    # She stands for half a minute and then shows her other side.
    leave(identifier, 1, 1, ["412"] * 30 + [TURNED] * 2, walking(*[0] * 32))

    # However many pictures looked alike before it, the new look is kept.
    [record] = records(register)
    assert record.crops == 2


def test_the_pictures_of_a_track_still_followed_are_kept_when_the_detector_stops(
    tmp_path,
):
    register = register_of(tmp_path)
    identifier = at_robot(register, "412")
    # She came out of the robot and is still in view.
    identifier.observe(SOURCE, observation(1, 0, []))
    identifier.observe(SOURCE, _exit_observation(1, 4, [(1, "412", PLACES[0])]))
    for second in range(5, 9):
        identifier.observe(
            SOURCE, _exit_observation(1, second, [(1, "412", PLACES[1])])
        )

    identifier.close()
    register.close()

    [record] = records(register)
    assert record.crops == 1


def lost(identifier, day, track, new, coat, last=PLACES[1], place=PLACES[1]):
    """A red cow steps over the robot's exit at second 4 and is four seconds in
    view as `track`, at last at `last`. Then the tracker follows `new`, with
    `coat`, at `place`, for eight seconds; then nobody is seen for a while."""
    register = identifier.register
    identifier.observe(SOURCE, observation(day, 0, []))
    identifier.observe(SOURCE, _exit_observation(day, 4, [(track, "412", PLACES[0])]))
    for second in range(5, 9):
        cows = [(track, "412", last if second == 8 else PLACES[1])]
        identifier.observe(SOURCE, _exit_observation(day, second, cows))
    for second in range(9, 17):
        identifier.observe(SOURCE, observation(day, second, [(new, coat, place)]))
        register.flush()
    for second in range(17, 29):
        identifier.observe(SOURCE, observation(day, second, []))
    register.flush()
    live = identifier.identity(SOURCE, new)
    assert live is not None
    return live.name, [(record.track, record.crops) for record in records(register)]


def test_a_new_track_where_a_followed_one_was_lost_goes_on_under_its_name(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path)
    identifier = at_robot(register, "412", "233", "87", "15", "16", "17")
    x1, y1, x2, y2 = PLACES[1]

    # The tracker gives her a new number where she stands. She shows her other
    # side, which is like her: the new track has her name and her visit goes
    # on with it, so that side is kept with the first.
    assert lost(identifier, 1, 1, 11, TURNED) == ("412", [(11, 2)])
    # A new track there that does not look like her is another cow.
    assert lost(identifier, 2, 2, 12, "233") == (None, [(11, 2), (2, 1)])
    # So is one that looks like her further away,
    assert lost(identifier, 3, 3, 13, TURNED, place=PLACES[3])[0] is None
    # and one over the robot's exit, where the next cow comes out, however near.
    beside, inside = (x1 - 30, y1, x2 - 30, y2), (x1 - 60, y1, x2 - 60, y2)
    assert lost(identifier, 4, 4, 14, TURNED, last=beside, place=inside)[0] is None
    # A new track has to look more like her than her own track has to: a
    # look that is only somewhat like her is another cow on a new track,
    assert lost(identifier, 5, 5, 15, FADED)[0] is None
    # and still her on her own, where it is kept as a new look.
    leave(identifier, 6, 6, ["412"] * 3 + [FADED] * 3, walking(*[0] * 6))
    assert records(register)[-1].crops == 2


def test_without_a_model_that_recognises_a_new_track_is_not_taken_for_a_lost_one(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path, recognising=False)
    identifier = at_robot(register, "412")

    # The likeness model finds the new track like her, as it finds others:
    # her visit ends where her track was lost.
    assert lost(identifier, 1, 1, 11, TURNED) == (None, [(1, 1)])


def test_a_named_track_is_followed_through_a_touch_while_it_still_looks_like_it(
    tmp_path, caplog
):
    caplog.set_level("INFO")
    register = register_of(tmp_path)
    identifier = at_robot(register, "412", "233", "87", "15")
    x1, y1, x2, y2 = PLACES[1]
    # A neighbour behind her, over more than half of her box.
    neighbour = (9, "87", (x1 + 20, y1, x2 + 20, y2))

    def left(day, track, looks, touched=range(9, 11)):
        """A red cow steps over the robot's exit at second 4 and is then in view
        with each of `looks` for a second, with a neighbour against her in
        the `touched` seconds; then nobody is seen."""
        identifier.observe(SOURCE, observation(day, 0, []))
        identifier.observe(
            SOURCE, _exit_observation(day, 4, [(track, "412", PLACES[0])])
        )
        for second, look in enumerate(looks, 5):
            beside = [neighbour] if second in touched else []
            cows = [*beside, (track, look, PLACES[1])]
            identifier.observe(SOURCE, observation(day, second, cows))
        for second in range(14, 26):
            identifier.observe(SOURCE, observation(day, second, []))
        register.flush()

    def kept():
        return [record.crops for record in records(register)]

    # No picture is kept while the neighbour is against her. She turns
    # meanwhile, and what she shows after it, yellow here, is unlike her
    # first pictures and like how she looked against the neighbour: she is
    # followed on and the new look is kept.
    left(1, 1, ["412"] * 4 + [TURNED] * 2 + ["15"] * 3)
    assert kept() == [2]
    # The log says what was kept of her and what kept pictures away.
    assert (
        "Keeping 2 of 5 picture(s) of 412; observations without one: "
        "2 partly under another"
    ) in caplog.text
    # One that looks like nothing she showed before, also against the
    # neighbour, may be the neighbour: her pictures end there.
    left(2, 2, ["412"] * 6 + ["15"] * 3)
    assert kept() == [2, 1]
    assert "3 of its 5 picture(s) are left out" in caplog.text
    # One touched all the way leaves no picture, so no sighting.
    left(3, 3, ["412"] * 9, touched=range(5, 14))
    assert kept() == [2, 1]
    assert (
        "Keeping 0 of 0 picture(s) of 87; observations without one: "
        "7 partly under another"
    ) in caplog.text
    # One touched as she got her name is followed on like any other.
    left(4, 4, ["412"] * 4 + [TURNED] * 5, touched=range(5, 9))
    assert kept() == [2, 1, 1]
    assert "Keeping 1 of 5 picture(s) of 15" in caplog.text


def test_a_neighbour_keeps_a_picture_away_by_its_outline_and_not_by_its_box(tmp_path):
    register = register_of(tmp_path)
    identifier = at_robot(register, "412")
    x1, y1, x2, y2 = PLACES[1]
    # A neighbour stands below her from the moment she leaves the robot. Its
    # box lies over a third of hers; its outline, the left half of its box,
    # over a sixth.
    neighbour = (9, "87", (x1, y1 + 40, x2, y2 + 40))
    identifier.observe(SOURCE, observation(1, 0, [], half=True))
    identifier.observe(SOURCE, observation(1, 4, [(1, "412", PLACES[0])], half=True))
    for second in range(5, 21):
        cows = [neighbour, (1, "412", PLACES[1])] if second < 9 else []
        identifier.observe(SOURCE, observation(1, second, cows, half=True))
    register.flush()

    [record] = records(register)
    assert record.crops == 1


def test_the_model_that_recognises_says_whether_a_track_still_shows_the_same_one(
    tmp_path,
):
    # She shows a look that the likeness model finds unlike her.
    looks = ["412"] * 3 + ["15"] * 3

    def kept(folder, **model):
        folder.mkdir()
        register = register_of(folder, **model)
        leave(at_robot(register, "412"), 1, 1, looks, walking(*[0] * 6))
        return [record.crops for record in records(register)]

    # Without a model that recognises, the likeness model says it is another
    # individual, and her pictures end there.
    assert kept(tmp_path / "likeness", recognising=False) == [1]
    # A model that recognises and finds the two looks alike says it is her:
    # the new look is kept.
    own = {"mean": "0,0,0", "std": "1,1,1"}
    assert kept(tmp_path / "recognising", metadata=own) == [2]


def test_without_a_model_a_track_goes_by_the_name_a_provider_or_a_person_gave_it(
    tmp_path, monkeypatch
):
    clock = [0.0]
    monkeypatch.setattr(register_module, "monotonic", lambda: clock[0])
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path, recognising=False)
    identifier = at_robot(register, "412")
    visit(identifier, 1, 1, "412")

    # The provider's sighting is her pictures and its record, and nothing more.
    [(sighting, given)] = provided(register).items()
    assert given == "412"
    assert sorted(path.name for path in (register.sightings / sighting).iterdir()) == [
        "crop-1.jpg",
        "sighting.json",
    ]
    live = identifier.identity(SOURCE, 1)
    assert live is not None and live.sighting != sighting
    assert (live.name, [c.name for c in live.candidates]) == ("412", ["412"])
    assert not list((register.sightings / live.sighting).glob("*.npy"))

    # Another track is nobody until a person names it, and is then named in
    # its events too.
    watch(identifier, 6, [(7, "412", PLACES[2])], start=30)
    register.flush()
    unnamed = identifier.identity(SOURCE, 7)
    assert unnamed is not None
    assert (unnamed.name, unnamed.candidates) == (None, ())
    name(register, {unnamed.sighting: "233"})
    named = identifier.identity(SOURCE, 7)
    assert named is not None and named.name == "233"
    [individual] = identifier.identify(event(1, [(7, "412", PLACES[2])]), "e" * 32)
    assert (individual.sighting, individual.name) == (unnamed.sighting, "233")

    # No groups file is written; once grace expires, only named sightings stay.
    clock[0] = register_module.GRACE
    register.tidy()
    assert not (register.directory / "groups.json").exists()
    kept = {path.name for path in register.sightings.iterdir()} - {".pending"}
    assert kept == {sighting, unnamed.sighting}


def test_a_track_a_person_names_is_followed_like_one_a_provider_named(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    watch(identifier, 6, [(1, "412", PLACES[0])])
    register.flush()
    live = identifier.identity(SOURCE, 1)
    assert live is not None
    name(register, {live.sighting: "412"})
    named = identifier.identity(SOURCE, 1)
    assert named is not None and named.name == "412"

    # She turns: green stands in for her other side.
    watch(identifier, 4, [(1, "233", PLACES[0])], start=6)
    watch(identifier, 12, [], start=10)
    register.flush()
    [(sighting, given)] = provided(register, "person").items()
    assert (given, sighting == live.sighting) == ("412", False)
    record = SightingRecord.model_validate_json(
        (register.sightings / sighting / "sighting.json").read_text()
    )
    assert (record.track, record.crops) == (1, 1)
    assert provided(register) == {}


def test_a_persons_word_stands_above_a_providers_and_the_last_provider_above_the_first(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)
    register = register_of(tmp_path, tags="2330", pictures={"visit": {"time_max": 3}})
    robot = ProviderPlace("Robot 1", Robot("412"), DEPARTURE, ROBOT_EXIT)
    identifier = TrackIdentifier(register, {SOURCE: [robot]})

    def shown():
        register.flush()
        live = identifier.identity(SOURCE, 1)
        assert live is not None
        return live

    # She comes out of the robot as 412, and a picture of her is kept so.
    identifier.observe(SOURCE, observation(1, 0, []))
    identifier.observe(SOURCE, _exit_observation(1, 4, [(1, "412", PLACES[0])]))
    for second in range(5, 11):
        identifier.observe(
            SOURCE, _exit_observation(1, second, [(1, "412", PLACES[1])])
        )
    assert shown().name == "412"
    [first] = provided(register)

    # A tag reader then reads 2330 on her: what was kept as 412 loses that name.
    watch_tagged(identifier, 6, start=11)
    assert shown().name == "2330"
    assert provided(register) == {}
    assert (register.sightings / first).exists()
    assert set(provided(register, "ear-tag").values()) == {"2330"}

    # A person says she is 87: that stands, and her pictures go by it.
    name(register, {shown().sighting: "87"})
    assert shown().name == "87"
    # She turns: green stands in for her other side.
    watch(identifier, 5, [(1, "233", PLACES[2])], start=17)
    register.flush()
    assert (provided(register), list(provided(register, "person").values())) == (
        {},
        ["87"],
    )

    # The name taken off again, the last provider's word is all there is.
    name(register, {})
    assert shown().name == "2330"
    register.flush()
    assert provided(register, "person") == {}


def test_repeated_refusal_cancels_unsaved_and_saved_bar_stub_but_keeps_person_name(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)

    class RefusalRobot:
        name = "agrigate"

        def __init__(self):
            self.outs = [(datetime(2026, 10, 1, 12, 0, 10), "61", "refused")]

        def named(self, place, after, until):
            return None

        def serving(self, place, at):
            return False

        def left(self, place, after):
            return [o for o in self.outs if o[0] > after]

    exit_dot = (0.16, 0.29)  # inside PLACES[0] = (20, 40, 80, 100) on 320x240
    robot = RefusalRobot()
    register = register_of(tmp_path)
    place = ProviderPlace("Robot 1", robot, DEPARTURE, exit_dot)
    identifier = TrackIdentifier(register, {SOURCE: [place]})

    # Track 1 comes out on first refusal and ends so its stub sighting is saved.
    for s in range(11, 17):
        identifier.observe(SOURCE, outlined(observation(1, s, [(1, "412", PLACES[0])])))
    for s in range(17, 30):
        identifier.observe(SOURCE, observation(1, s, []))
    register.flush()
    [stub_id] = provided(register, "agrigate")
    assert (register.sightings / stub_id).is_dir()

    # Same cow refused again 30 s later -> stub sighting is deleted.
    robot.outs.append((datetime(2026, 10, 1, 12, 0, 40), "61", "refused"))
    identifier.observe(SOURCE, outlined(observation(1, 41, [(2, "412", PLACES[0])])))
    register.flush()
    assert provided(register, "agrigate") == {}
    assert not (register.sightings / stub_id).exists()

    # Track 2 gets named by the second refusal; a person confirms its saved
    # sighting; a third refusal must NOT remove the person-named sighting.
    for s in range(42, 46):
        identifier.observe(SOURCE, outlined(observation(1, s, [(2, "412", PLACES[0])])))
    for s in range(46, 59):
        identifier.observe(SOURCE, observation(1, s, []))
    register.flush()
    [kept_id] = provided(register, "agrigate")
    name(register, {kept_id: "61"})
    robot.outs.append((datetime(2026, 10, 1, 12, 1, 10), "61", "refused"))
    identifier.observe(
        SOURCE,
        Observation(
            datetime(2026, 10, 1, 12, 1, 11),
            observation(1, 0, []).image,
            {},
            (),
        ),
    )
    register.flush()
    assert (register.sightings / kept_id).is_dir()


def test_refusal_cancellation_follows_take_over_handoff(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking_module, "LOOKING", 0)

    class RefusalRobot:
        name = "agrigate"

        def __init__(self):
            self.outs = [(datetime(2026, 10, 1, 12, 0, 10), "61", "refused")]

        def named(self, place, after, until):
            return None

        def serving(self, place, at):
            return False

        def left(self, place, after):
            return [o for o in self.outs if o[0] > after]

    exit_dot = (0.16, 0.29)
    robot = RefusalRobot()
    register = register_of(tmp_path)
    place = ProviderPlace("Robot 1", robot, DEPARTURE, exit_dot)
    identifier = TrackIdentifier(register, {SOURCE: [place]})

    # Track 1 gets named on refusal and steps away from the exit with a visit picture.
    for s in range(11, 15):
        identifier.observe(SOURCE, outlined(observation(1, s, [(1, "412", PLACES[0])])))
    identifier.observe(SOURCE, outlined(observation(1, 15, [(1, "412", PLACES[1])])))
    register.flush()
    # Tracker breaks off the exit: track 2 appears at the same spot with same
    # colour and takes over track 1's followed visit.
    for s in range(16, 20):
        identifier.observe(SOURCE, outlined(observation(1, s, [(2, "412", PLACES[1])])))
    register.flush()
    # Track 2 ends so its bar-stub sighting is saved under "61".
    for s in range(20, 33):
        identifier.observe(SOURCE, observation(1, s, []))
    register.flush()
    [stub_id] = provided(register, "agrigate")

    # Cow 61 is refused again within repeat_max -> cancels track 1, which
    # follows the handover chain to track 2 and removes its stub sighting.
    robot.outs.append((datetime(2026, 10, 1, 12, 0, 40), "61", "refused"))
    identifier.observe(SOURCE, observation(1, 41, []))
    register.flush()
    assert provided(register, "agrigate") == {}
    assert not (register.sightings / stub_id).exists()


def test_track_identifier_filters_delayed_let_outs_only_against_configured_peers(
    tmp_path,
):
    class MultiPlaceProvider:
        name = "agrigate"

        def __init__(self):
            self.outs: dict[str, list[tuple[datetime, str, str]]] = {
                "robot 1": [(datetime(2026, 10, 1, 12, 0, 10), "80", "visitEnded")],
                "melkrobot 1 (master)": [
                    (datetime(2026, 10, 1, 12, 0, 14), "80", "visitEnded")
                ],
                "robot 2": [],
            }

        def named(self, place, after, until):
            hits = [
                who
                for moment, who, _ in self.outs.get(place.lower(), ())
                if after < moment <= until
            ]
            return hits[-1] if hits else None

        def serving(self, place, when):
            return False

        def left(self, place, after):
            return [e for e in self.outs.get(place.lower(), ()) if e[0] > after]

        def identified(self, place, after):
            return None

    provider = MultiPlaceProvider()
    register = register_of(tmp_path)
    exit_dot = (0.16, 0.29)
    cam2 = "rtsp://camera.invalid/stream2"
    configured = ("Robot 1", "Robot 2")
    r1 = ProviderPlace("Robot 1", provider, DEPARTURE, exit_dot, peers=configured)
    r2 = ProviderPlace("Robot 2", provider, DEPARTURE, exit_dot, peers=configured)
    identifier = TrackIdentifier(register, {SOURCE: [r1], cam2: [r2]})

    for s in range(20, 24):
        identifier.observe(SOURCE, outlined(observation(1, s, [(1, "412", PLACES[0])])))
    # Only configured Robot 2 becomes a peer — never the unconfigured Melkrobot twin.
    assert r1.peers == ("Robot 2",)
    assert identifier._tracks[SOURCE][1].given is not None
    assert identifier._tracks[SOURCE][1].given.name == "80"

    # When cow 73 appears at watched Robot 2 before the track arrives, drop it.
    provider.outs["robot 1"].append(
        (datetime(2026, 10, 1, 12, 1, 0), "73", "visitEnded")
    )
    provider.outs["robot 2"].append((datetime(2026, 10, 1, 12, 1, 10), "73", "refused"))
    for s in range(20, 38):
        obs = outlined(observation(1, s, [(2, "233", PLACES[0])]))
        identifier.observe(SOURCE, replace(obs, date=obs.date + timedelta(minutes=1)))
    assert identifier._tracks[SOURCE][2].given is None
    register.close()


def test_track_identifier_normalises_outlines_for_exit_departures(tmp_path):
    start = datetime(2026, 10, 1, 12, 0, 0)

    class ExitRobot:
        name = "agrigate"

        def named(self, place, after, until):
            return None

        def serving(self, place, at):
            return False

        def left(self, place, after):
            moment = start + timedelta(seconds=10)
            return [(moment, "45", "visitEnded")] if moment > after else []

    place = ProviderPlace("Robot 1", ExitRobot(), DEPARTURE, exit=(0.75, 0.25))
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register, {SOURCE: [place]})
    image = np.zeros((100, 200, 3), np.uint8)
    # Box covers (150, 25) == (0.75, 0.25); outline stays below y=32.
    miss = ((120, 32), (180, 32), (180, 50), (120, 50))
    hit = ((140, 15), (165, 15), (165, 40), (140, 40))
    for second in range(10, 15):
        outline = () if second == 12 else miss
        box = BoundingBox(120, 10, 180, 50, "cow", 0.9, 1, outline)
        identifier.observe(
            SOURCE,
            Observation(start + timedelta(seconds=second), image, {"cow": 0.9}, (box,)),
        )
    assert identifier._tracks[SOURCE][1].given is None
    for second in range(15, 19):
        box = BoundingBox(120, 10, 180, 50, "cow", 0.9, 2, hit)
        identifier.observe(
            SOURCE,
            Observation(start + timedelta(seconds=second), image, {"cow": 0.9}, (box,)),
        )
    given = identifier._tracks[SOURCE][2].given
    assert given is not None and given.name == "45"
    register.close()


def test_visit_beside_gate_skips_frames_closer_to_cooccurring_neighbour(tmp_path):
    register = register_of(tmp_path)
    # Two distinct red/green-ish colours whose cosine stays above same_min (0.3)
    # so `same_min` alone would not cut the switch, while the neighbour is green.
    own_img, bridge_img, other_img = (
        np.full((60, 60, 3), colour, np.uint8)
        for colour in ((0, 20, 250), (0, 150, 180), (0, 250, 20))
    )
    assert register.model is not None
    other_vec = register.model.embed([other_img])

    visit = visits_module.Visit(register.rules, track_id=1)
    t0 = datetime(2026, 10, 1, 12, 0, 0)
    visit.pictures = [
        crops_module.Seen(3600, t0, own_img, ()),
        crops_module.Seen(3600, t0 + timedelta(seconds=1), bridge_img, ()),
        crops_module.Seen(3600, t0 + timedelta(seconds=2), other_img, ()),
    ]
    # Without beside vectors, all three frames pass same_min.
    without_beside = visits_module.select_unlike(register, "412", visit)
    assert len(without_beside) == 3

    # With the neighbour's colour sighting beside, the neighbour-like frame is skipped
    # while own frames (including the closer bridge frame) are kept.
    with_beside = visits_module.select_unlike(
        register, "412", visit, beside={False: [other_vec]}
    )
    assert len(with_beside) == 2
    assert np.array_equal(with_beside[0].picture, own_img)
    assert not any(np.array_equal(seen.picture, other_img) for seen in with_beside)

    # Cross-modality neighbour (monochrome=True) does not filter colour visit frames.
    cross_mode = visits_module.select_unlike(
        register, "412", visit, beside={True: [other_vec]}
    )
    assert len(cross_mode) == len(without_beside)
    register.close()

    # Without a recognition model, the beside gate is skipped safely.
    no_model_dir = tmp_path / "no-model"
    no_model_dir.mkdir()
    no_model_register = register_of(no_model_dir, recognising=False)
    nm_visit = visits_module.Visit(no_model_register.rules, track_id=1)
    nm_visit.pictures = list(visit.pictures)
    assert len(
        visits_module.select_unlike(
            no_model_register, "412", nm_visit, beside={False: [other_vec]}
        )
    ) == len(visits_module.select_unlike(no_model_register, "412", nm_visit))
    no_model_register.close()


def test_twilight_visit_keeps_opening_modality_and_vectors_of_skips_quarantined(
    tmp_path,
):
    class TwilightModel:
        key = "twilight-v1"

        def embed(self, images):
            # Cosine between colour [1, 0, 0] and monochrome [0.6, 0.8, 0] is
            # 0.6: clears same_min (0.3) and stays under alike_max (0.8), so
            # only the modality lock drops the infrared frame.
            return np.stack(
                [
                    np.array(
                        [0.6, 0.8, 0.0]
                        if crops_module.is_monochrome(image)
                        else [1.0, 0.0, 0.0],
                        np.float32,
                    )
                    for image in images
                ]
            )

    register = register_of(tmp_path)
    register.model = TwilightModel()  # type: ignore[assignment]
    register.likeness = TwilightModel()  # type: ignore[assignment]
    colour_img = np.full((60, 60, 3), (20, 120, 220), np.uint8)
    mono_img = np.full((60, 60, 3), 120, np.uint8)
    t0 = datetime(2026, 10, 1, 18, 0, 0)
    visit = visits_module.Visit(register.rules, track_id=1)
    visit.pictures = [
        crops_module.Seen(3600, t0, colour_img, ()),
        crops_module.Seen(3600, t0 + timedelta(seconds=1), mono_img, ()),
    ]
    kept = visits_module.select_unlike(register, "412", visit)
    assert len(kept) == 1
    assert np.array_equal(kept[0].picture, colour_img)

    # vectors_of skips quarantined sightings and filters strictly by modality.
    sid_clean = "1" * 32
    sid_bad = "2" * 32
    sid_mono = "3" * 32
    for sid, img, mono_flag in (
        (sid_clean, colour_img, False),
        (sid_bad, np.full((60, 60, 3), (240, 10, 10), np.uint8), False),
        (sid_mono, mono_img, True),
    ):
        rec = SightingRecord(
            id=sid,
            camera="a" * 12,
            label="cow",
            track=1,
            seen="2026-10-01T12:00:00",
            crops=1,
            monochrome=mono_flag,
        )
        register.save(
            rec, [img], register.model.embed([img]), Given(name="412", by="agrigate")
        )
    known = register.known()
    with register._lock:
        register._known = replace(known, quarantined=frozenset({sid_bad}))
    colour_vecs = register.vectors_of("412", monochrome=False)
    mono_vecs = register.vectors_of("412", monochrome=True)
    assert len(colour_vecs) == 1
    assert len(mono_vecs) == 1
    np.testing.assert_allclose(colour_vecs[0], register.model.embed([colour_img]))
    np.testing.assert_allclose(mono_vecs[0], register.model.embed([mono_img]))

    # kept_of also skips quarantined sightings and filters by modality so neither
    # a quarantined colour sighting nor a monochrome sighting blocks novelty.
    kept_colour = register.kept_of("412", monochrome=False)
    kept_mono = register.kept_of("412", monochrome=True)
    assert len(kept_colour) == 1
    assert len(kept_mono) == 1
    with register._lock:
        register._known = replace(known, quarantined=frozenset({sid_clean, sid_bad}))
    visit_colour_again = visits_module.Visit(register.rules, track_id=2)
    visit_colour_again.pictures = [crops_module.Seen(3600, t0, colour_img, ())]
    assert len(visits_module.select_unlike(register, "412", visit_colour_again)) == 1
    register.close()


def test_visit_beside_gate_carries_across_handover_and_ignores_same_name(tmp_path):
    register = register_of(tmp_path)
    identifier = TrackIdentifier(register)
    own_img, bridge_img, other_img = (
        np.full((60, 60, 3), colour, np.uint8)
        for colour in ((0, 20, 250), (0, 150, 180), (0, 250, 20))
    )
    assert register.model is not None
    t0 = datetime(2026, 10, 1, 12, 0, 0)
    seen_frames = [
        crops_module.Seen(3600, t0 + timedelta(seconds=i), img, ())
        for i, img in enumerate((own_img, bridge_img, other_img))
    ]

    # Real `_take_over`: old track 10 has a whole saved sighting matching
    # `bridge_img` and is added to `t_new.beside` so `crops == 2` only holds
    # when `- visit.own_tracks` excludes it. Track 20 (`whole=True`) drops
    # `other_img`, while partial track 21 (`whole=False`) is ignored.
    t_old = tracking_module._Track("cow", t0, track_id=10)
    t_old.box = BoundingBox(40, 40, 100, 100, "cow", 0.9, 10)
    t_old.beside.update({20, 21})
    t_old.sighting = _done_sighting("c" * 32, register.model.embed([bridge_img]))  # type: ignore[assignment]
    t_old.provided = Given(name="412", by="agrigate")
    old_visit = visits_module.Visit(register.rules, track_id=10)
    old_visit.pictures = [seen_frames[0]]
    t_old.leaving = (t0, old_visit)

    t_other = tracking_module._Track("cow", t0, track_id=20)
    t_other.sighting = _done_sighting("d" * 32, register.model.embed([other_img]))  # type: ignore[assignment]
    t_partial = tracking_module._Track("cow", t0, track_id=21)
    t_partial.sighting = _done_sighting(  # type: ignore[assignment]
        "e" * 32, register.model.embed([bridge_img]), whole=False
    )
    t_new = tracking_module._Track("cow", t0 + timedelta(seconds=1), track_id=11)
    t_new.beside.add(10)
    tracks = {10: t_old, 11: t_new, 20: t_other, 21: t_partial}
    identifier._tracks[SOURCE] = tracks
    take_img = np.full((240, 320, 3), BARN, np.uint8)
    take_img[40:100, 40:100] = (0, 20, 250)
    take_box = BoundingBox(40, 40, 100, 100, "cow", 0.9, 11)
    with identifier._lock:
        identifier._take_over(
            SOURCE,
            tracks,
            {11},
            11,
            t_new,
            Observation(t0 + timedelta(seconds=1), take_img, {"cow": 0.9}, (take_box,)),
            take_box,
        )
    register.flush()
    assert t_new.leaving is not None
    assert t_new.leaving[1].own_tracks == {10, 11} and 20 in t_new.leaving[1].beside
    t_new.leaving[1].pictures.extend(seen_frames[1:])
    with identifier._lock:
        identifier._follow(SOURCE, 11, t_new)
    register.flush()
    saved_record = SightingRecord.model_validate_json(
        (register.sightings / t_new.named[0] / "sighting.json").read_bytes()
    )
    assert saved_record.crops == 2

    # Same given name on neighbour track 20 is NOT treated as a distinct neighbour.
    t_other.provided = Given(name="412", by="agrigate")
    same_visit = visits_module.Visit(register.rules, track_id=12)
    same_visit.pictures = list(seen_frames)
    t_same = tracking_module._Track("cow", t0 + timedelta(seconds=5), track_id=12)
    t_same.beside.add(20)
    t_same.provided = Given(name="412", by="agrigate")
    t_same.leaving = (t0 + timedelta(seconds=5), same_visit)
    identifier._tracks[SOURCE][12] = t_same
    with identifier._lock:
        identifier._follow(SOURCE, 12, t_same)
    register.flush()
    assert len(t_same.named) == 1
    register.close()


def test_stale_track_id_reuse_drops_old_identity_and_scopes_refusal_cancel(tmp_path):
    reg = register_of(tmp_path)
    start = datetime(2026, 10, 1, 12, 0, 0)
    spot = (80, 60, 160, 140)
    exit_box = (80, 60, 160, 140)

    class RefusalRobot:
        name = "agrigate"

        def __init__(self):
            self.outs = [(start + timedelta(seconds=1), "412", "refused")]

        def named(self, place, after, until):
            return None

        def serving(self, place, at):
            return False

        def left(self, place, after):
            return [out for out in self.outs if out[0] > after]

        def identified(self, place, after):
            return None

    robot = RefusalRobot()
    place = ProviderPlace(
        "Robot 1",
        robot,
        DepartureConfig(**cow()["providers"]["departure"]),
        exit=(120 / 320, 100 / 240),
    )
    ident = TrackIdentifier(reg, places={SOURCE: [place]})

    # Track 7 exits Robot 1 under a refusal, gets named "412", saves a visit.
    for sec in range(0, 8):
        obs = outlined(observation(1, sec, [(7, "412", exit_box)]))
        ident.observe(SOURCE, obs)
    reg.flush()
    old_track = ident._tracks[SOURCE][7]
    assert old_track.given is not None and old_track.given.name == "412"

    # After an outage longer than GONE/end_away (15s), tracker reuses ID 7 for a new cow.
    for sec in range(23, 29):
        ident.observe(SOURCE, observation(1, sec, [(7, "233", spot)]))
    reg.flush()
    new_track = ident._tracks[SOURCE][7]
    assert new_track is not old_track
    assert new_track.given is None
    assert ident.identity(SOURCE, 7).name is None  # type: ignore[union-attr]
    # Old track's visit was finalized and saved on retirement.
    assert old_track.named

    # Now a repeated refusal arrives within repeat_max: it must discard the old
    # track's bar-stub sighting without touching the new track occupying ID 7.
    new_track.provided = Given(name="233", by="agrigate")
    robot.outs.append((start + timedelta(seconds=28), "412", "refused"))
    ident.observe(SOURCE, observation(1, 29, [(7, "233", spot)]))
    reg.flush()
    assert new_track.provided is not None and new_track.provided.name == "233"
    assert not old_track.named
    assert "412" not in reg.known().names.values()
    reg.close()


def test_confirmed_sighting_follow_up_visit_does_not_leak_into_calibration(tmp_path):
    reg = register_of(tmp_path)
    ident = TrackIdentifier(reg)
    start = datetime(2026, 10, 1, 12, 0, 0)
    spot = (80, 60, 160, 140)

    # Save initial sighting S1 of track 1.
    _observe_span(ident, start, range(0, 6), [(1, "412", spot)])
    reg.flush()
    s1 = ident.identity(SOURCE, 1).sighting  # type: ignore[union-attr]

    # Farmer answers Yes (confirmed=True) on S1 in names.json.
    (reg.directory / "names.json").write_text(
        NamesFile(names={s1: "412"}, confirmed=[s1]).model_dump_json(),
        encoding="utf-8",
    )
    ident._looked = -tracking_module.LOOKING
    assert ident.identity(SOURCE, 1).name == "412"  # type: ignore[union-attr]

    # Track continues with a novel view -> _Visit saves follow-up S2 in provided.json.
    _observe_span(ident, start, range(6, 10), [(1, (0, 200, 100), spot)])
    ident.close()
    reg.flush()

    raw_provided = (reg.directory / "provided.json").read_text(encoding="utf-8")
    provided = ProvidedFile.model_validate_json(raw_provided).names
    follow_ups = [sid for sid in provided if sid != s1]
    assert len(follow_ups) == 1
    s2 = follow_ups[0]
    assert provided[s2].confirmed is True
    assert '"confirmed":true' in raw_provided.replace(" ", "")

    # Both S1 and derived S2 must be excluded from calibration asking (`confirmed`).
    known = reg.known()
    assert s1 in known.confirmed and s2 in known.confirmed

    # Unconfirmed provider entries omit `confirmed` on disk and remain asking.
    s3 = "c" * 32
    rec3 = SightingRecord(
        id=s3,
        camera="a" * 12,
        label="cow",
        track=2,
        seen="2026-10-02T12:00:00",
        crops=1,
        monochrome=False,
    )
    patch = np.full((60, 60, 3), (0, 0, 255), np.uint8)
    assert reg.model is not None
    reg.save(rec3, [patch], reg.model.embed([patch]), Given(name="412", by="agrigate"))
    raw_after = (reg.directory / "provided.json").read_text(encoding="utf-8")
    assert f'"{s3}":{{"name":"412","by":"agrigate"}}' in raw_after.replace(" ", "")
    assert s3 not in reg.known().confirmed
    reg.close()


def test_take_over_rejects_cross_modality_mixed_visit_unusable_and_duplicate_ts(
    tmp_path,
):
    class HighCrossModalModel:
        key = "high-cross-v1"

        def embed(self, images):
            out = []
            for img in images:
                # Special colour sentinel (blue=10, green=20, red=30) -> unusable zero vector.
                if int(img[30, 30, 0]) == 10 and int(img[30, 30, 2]) == 30:
                    out.append(np.array([0.0, 0.0, 0.0], np.float32))
                elif crops_module.is_monochrome(img):
                    # High cosine (0.95) with colour [1, 0, 0], so ONLY modality
                    # filtering prevents false cross-modal takeover.
                    out.append(np.array([0.95, 0.31225, 0.0], np.float32))
                elif int(img[30, 30, 2]) > 200:
                    out.append(np.array([-1.0, 0.0, 0.0], np.float32))
                else:
                    out.append(np.array([1.0, 0.0, 0.0], np.float32))
            return np.stack(out)

    reg = register_of(tmp_path)
    reg.model = HighCrossModalModel()  # type: ignore[assignment]
    ident = TrackIdentifier(reg)
    t0 = datetime(2026, 10, 1, 12, 0, 0)
    red_img = np.full((60, 60, 3), (0, 0, 250), np.uint8)
    blue_img = np.full((60, 60, 3), (200, 100, 20), np.uint8)
    mono_img = np.full((60, 60, 3), 200, np.uint8)
    blue_frame = np.full((240, 320, 3), (200, 100, 20), np.uint8)
    mono_frame = np.full((240, 320, 3), 200, np.uint8)
    zero_colour_frame = np.full((240, 320, 3), (10, 20, 30), np.uint8)
    # Colour frame with grey interior inside outline + coloured exterior outside:
    # must be classified as colour BEFORE masking!
    grey_fg_colour_bg = np.full((240, 320, 3), (200, 100, 20), np.uint8)
    grey_fg_colour_bg[50:90, 50:90] = (180, 180, 180)
    box = BoundingBox(40, 40, 100, 100, "cow", 0.9, 11)
    inner_box = BoundingBox(
        40,
        40,
        100,
        100,
        "cow",
        0.9,
        11,
        outline=((50, 50), (90, 50), (90, 90), (50, 90)),
    )

    def attempt(visit_pics, frame, use_box=box, *, bump_seen=False):
        old = tracking_module._Track("cow", t0, track_id=10)
        old.box = BoundingBox(40, 40, 100, 100, "cow", 0.9, 10)
        old.provided = Given(name="412", by="agrigate")
        visit = visits_module.Visit(reg.rules, track_id=10)
        visit.pictures = list(visit_pics)
        old.leaving = (t0, visit)
        new = tracking_module._Track("cow", t0 + timedelta(seconds=1), track_id=11)
        tracks = {10: old, 11: new}
        ident._tracks[SOURCE] = tracks
        gate = Event()
        if bump_seen:
            reg.submit(lambda: gate.wait(timeout=5.0))
        with ident._lock:
            ident._take_over(
                SOURCE,
                tracks,
                {11},
                11,
                new,
                Observation(t0 + timedelta(seconds=1), frame, {"cow": 0.9}, (use_box,)),
                use_box,
            )
            if bump_seen:
                old.seen_count += 1
        gate.set()
        reg.flush()
        return new.given is not None

    # 0. Positive control: matching colour visit transfers cleanly.
    assert attempt([crops_module.Seen(3600, t0, blue_img, ())], blue_frame)

    # 1. Mixed-modality visit: red opening (-1.0) + grey crop (+0.95 to blue) rejected.
    assert not attempt(
        [
            crops_module.Seen(3600, t0, red_img, ()),
            crops_module.Seen(3600, t0 + timedelta(seconds=1), mono_img, ()),
        ],
        blue_frame,
    )

    # 2. Pure cross-modality (colour visit -> mono new track) blocked despite 0.95 sim.
    assert not attempt([crops_module.Seen(3600, t0, blue_img, ())], mono_frame)

    # 3. Pre-masking modality check: mono visit must NOT transfer to colour crop whose
    # foreground inside outline is grey (becomes mono only after masking).
    assert not attempt(
        [crops_module.Seen(3600, t0, mono_img, ())],
        grey_fg_colour_bg,
        use_box=inner_box,
    )

    # 4. Unusable zero vector (same colour modality!) rejected safely.
    assert not attempt([crops_module.Seen(3600, t0, blue_img, ())], zero_colour_frame)

    # 5. Duplicate-timestamp re-observation of old blocks queued handover even at +1.0 sim.
    assert not attempt(
        [crops_module.Seen(3600, t0, blue_img, ())], blue_frame, bump_seen=True
    )
    reg.close()


def test_refusal_cancel_marks_confirmed_follow_up_sightings(tmp_path):
    reg = register_of(tmp_path)
    ident = TrackIdentifier(reg)
    t_c = datetime(2026, 10, 1, 12, 5, 0)
    spot = (80, 60, 160, 140)

    # Confirm 412 on track 10 while an independent refusal also gave 412,
    # save a novel follow-up, then cancel the refusal -> follow-up MUST
    # become confirmed=True and enter known.confirmed!
    _observe_span(ident, t_c, range(0, 6), [(10, "412", spot)])
    with ident._lock:
        ident._name(
            SOURCE,
            ident._tracks[SOURCE][10],
            Given(name="412", by="agrigate"),
            t_c,
        )
    reg.flush()
    s1 = ident.identity(SOURCE, 10).sighting  # type: ignore[union-attr]
    (reg.directory / "names.json").write_text(
        NamesFile(names={s1: "412"}, confirmed=[s1]).model_dump_json(),
        encoding="utf-8",
    )
    ident._looked = -tracking_module.LOOKING
    ident.identity(SOURCE, 10)
    _observe_span(ident, t_c, range(6, 10), [(10, (0, 200, 100), spot)])
    with ident._lock:
        ident._follow(SOURCE, 10, ident._tracks[SOURCE][10])
    reg.flush()
    t10 = ident._tracks[SOURCE][10]
    assert t10.named
    follow_up_id = t10.named[0]
    assert follow_up_id not in reg.known().confirmed

    with ident._lock:
        ident._cancel_provided(SOURCE, ident._tracks[SOURCE], 10, "agrigate")
    reg.flush()
    assert follow_up_id in reg.known().confirmed
    reg.close()
