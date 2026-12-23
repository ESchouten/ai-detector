from dataclasses import replace

from aidetector.adapters.individuals.tracking import TrackIdentifier
from aidetector.domain.models import DetectionEvent
from aidetector.following import Followers, Identifiers
from tests.adapters.individuals.helpers import (
    PLACES,
    SOURCE,
    picture,
    register_of,
    say,
)


def barn(second):
    """A cow and a goat, as one picture shows them."""
    seen = picture(second, [(1, "412", PLACES[0]), (2, "233", PLACES[3])])
    cow, goat = seen.boxes
    return replace(seen, boxes=(cow, replace(goat, label="goat")))


def test_a_cow_and_a_goat_with_one_name_are_two_individuals(tmp_path):
    registers = [
        register_of(tmp_path / kind, kind=kind, labels=[kind], recognising=False)
        for kind in ("cow", "goat")
    ]
    kinds = [TrackIdentifier(register) for register in registers]
    followers, identifiers = Followers(kinds), Identifiers(kinds)
    for second in range(6):
        followers.observe(SOURCE, barn(second), None)
        for register in registers:
            register.flush()

    both = [followers.identity(SOURCE, track) for track in (1, 2)]
    assert [(one.kind, one.name) for one in both] == [("cow", None), ("goat", None)]
    assert followers.identity(SOURCE, 3) is None
    for register, one in zip(registers, both, strict=True):
        assert (register.sightings / one.sighting).is_dir()
        say(register, {one.sighting: "412"})

    event = DetectionEvent(SOURCE, tuple(map(barn, range(6))))
    assert [
        (one.track_id, one.kind, one.name) for one in identifiers.identify(event)
    ] == [(1, "cow", "412"), (2, "goat", "412")]
