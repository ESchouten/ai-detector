"""Which cameras and detectors the individuals of each kind are followed on."""

from dataclasses import replace

from aidetector.adapters.individuals.folder import Folder
from aidetector.adapters.individuals.notes import Notes
from aidetector.adapters.individuals.outside import OutsideSystems
from aidetector.configuration.settings import Config
from aidetector.contract.individuals import Finding
from aidetector.domain.models import DetectionEvent
from aidetector.following import (
    Following,
    followed,
    open_places,
    read_cameras,
)
from tests.adapters.individuals.helpers import (
    OTHER,
    PLACES,
    SOURCE,
    follower_of,
    picture,
    register_of,
    say,
)
from tests.support.individuals import READER_RULES, cow

FOLLOWS = {"model": "seg.pt", "task": "segment", "tracking": True}


def barn(second):
    """A cow and a goat, as one picture shows them."""
    seen = picture(second, [(1, "412", PLACES[0]), (2, "233", PLACES[3])])
    cow, goat = seen.boxes
    return replace(seen, boxes=(cow, replace(goat, label="goat")))


def test_a_cow_and_a_goat_with_one_name_are_two_individuals(tmp_path):
    registers = [
        register_of(tmp_path / kind, recognising=False) for kind in ("cow", "goat")
    ]
    kinds = [
        follower_of(register, kind=kind, labels=[kind])
        for register, kind in zip(registers, ("cow", "goat"), strict=True)
    ]
    following = Following(kinds, {SOURCE})
    for second in range(6):
        following.observe(SOURCE, barn(second), None)
        for kind in kinds:
            kind.flush()

    both = [following.identity(SOURCE, track) for track in (1, 2)]
    assert [(one.kind, one.name) for one in both] == [("cow", None), ("goat", None)]
    assert following.identity(SOURCE, 3) is None
    for register, one in zip(registers, both, strict=True):
        say(register, {one.sighting: "412"})

    event = DetectionEvent(SOURCE, tuple(map(barn, range(6))))
    assert [
        (one.track_id, one.kind, one.name) for one in following.identify(event)
    ] == [(1, "cow", "412"), (2, "goat", "412")]


def test_one_detector_follows_a_camera_and_every_detector_names_who_was_there(tmp_path):
    register = register_of(tmp_path, recognising=False)
    kinds = [follower_of(register)]
    # Both follow what they see, and their numbers say nothing to each other.
    first, second = Following(kinds, {SOURCE}), Following(kinds, {OTHER})
    for moment in range(6):
        for detector, number in (first, 1), (second, 7):
            for camera in SOURCE, OTHER:
                seen = picture(moment, [(number, "412", PLACES[0])])
                detector.observe(camera, seen, None)
        kinds[0].flush()
    assert first.identity(SOURCE, 1) and second.identity(OTHER, 7)
    assert first.identity(OTHER, 1) is second.identity(SOURCE, 7) is None

    event = DetectionEvent(
        SOURCE, tuple(picture(s, [(7, "412", PLACES[0])]) for s in range(6))
    )
    for detector in first, second:
        [individual] = detector.identify(event)
        assert replace(individual, places=()) == first.identity(SOURCE, 1)


def test_a_camera_is_followed_by_the_first_detector_that_can(tmp_path):
    def config(individuals):
        reader = {"finder": "words.pt", "reader": "reader.onnx", **READER_RULES}
        return Config.model_validate(
            {
                "cameras": {
                    "pen": {"source": "0", "readers": ["ear-tag"]},
                    "yard": {"source": "1", "readers": ["ear-tag"]},
                    "road": {"source": "2"},
                },
                "detectors": {
                    # It finds objects without following them.
                    "calving": {
                        "cameras": {"pen": {}, "road": {}},
                        "yolo": {"model": "a.pt"},
                    },
                    "heat": {"cameras": {"pen": {}}, "yolo": FOLLOWS},
                    "herd": {"cameras": {"pen": {}, "yard": {}}, "yolo": FOLLOWS},
                },
                "individuals": {
                    kind: cow(labels=kind, readers={"ear-tag": reader})
                    for kind in individuals
                },
            }
        )

    assert followed(config(["cow", "goat"])) == {"pen": "heat", "yard": "herd"}
    assert read_cameras(config(["cow"]), "herd") == ["yard"]
    assert followed(config([])) == {}


CONNECTED = {"agrigate": {"url": "http://localhost:8099"}}


def test_places_are_opened_on_the_cameras_they_are_marked_on(tmp_path):
    notes = Notes(Folder(tmp_path / "individuals"))
    notes.keep_finding("cam-1", "Robot 1", Finding(exit=(0.4, 0.4)))
    notes.keep_finding("cam-2", "Robot 2", Finding(exit=(0.6, 0.2)))
    outside = OutsideSystems(tmp_path)

    def opened(exits, outside=outside, providers=CONNECTED):
        config = Config.model_validate(
            {
                "cameras": {
                    camera: {"source": source, "exits": {"agrigate": exits[camera]}}
                    if camera in exits
                    else {"source": source}
                    for camera, source in (("cam-1", "0"), ("cam-2", "1"))
                },
                "detectors": {"barn": {"cameras": {"cam-1": {}}, "yolo": FOLLOWS}},
                "individuals": {"cow": cow()},
                "providers": providers,
            }
        )
        return {
            camera: [
                # Whether its exit is still to be found.
                (place.name, place.exit, place.finding is not None)
                for place in open_places(camera, "cow", config, notes, outside)
            ]
            for camera in ("cam-1", "cam-2")
        }

    assert opened({}) == {"cam-1": [], "cam-2": []}
    exits = {
        "cam-1": {"Robot 1": "auto", "Robot 2": "auto"},
        "cam-2": {"Robot 1": (0.7, 0.3)},
    }
    assert opened(exits) == {
        "cam-1": [("Robot 1", (0.4, 0.4), False), ("Robot 2", None, True)],
        "cam-2": [("Robot 1", (0.7, 0.3), False)],
    }
    # Nobody says who is there without the application, or once it is turned off.
    nobody = {"cam-1": [], "cam-2": []}
    assert opened(exits, outside=None) == opened(exits, providers={}) == nobody
