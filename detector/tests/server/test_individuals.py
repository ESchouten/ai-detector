"""The individuals the detector keeps, and the names people give them."""

import json
import shutil
from datetime import datetime

import pytest

from aidetector.contract.recordings import IndividualMetadata
from aidetector.server.individuals import Individuals
from aidetector.server.problems import Problem

OUTLINE = [(1, 2), (30, 2), (30, 40)]
CAMERA = "c" * 12


def id(digit: str) -> str:
    return digit * 32


@pytest.fixture
def individuals(tmp_path):
    return Individuals(tmp_path / "individuals")


@pytest.fixture
def cows(individuals):
    folder = individuals.of("cow")
    folder.directory.mkdir(parents=True)
    return folder


def sighting(folder, sighting_id, seen):
    """A sighting as the detector publishes it."""
    directory = folder.directory / "sightings" / sighting_id
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "crop-1.jpg").write_text("picture")
    file = {
        "version": 1,
        "id": sighting_id,
        "camera": CAMERA,
        "label": "cow",
        "track": 1,
        "seen": seen,
        "crops": 1,
        "outlines": [OUTLINE],
    }
    (directory / "sighting.json").write_text(json.dumps(file))


def provide(folder, **names):
    names = {id(digit): {"name": name, "by": by} for digit, (name, by) in names.items()}
    (folder.directory / "provided.json").write_text(
        json.dumps({"version": 1, "names": names})
    )


def name(folder, digits, wanted, confirmed=False):
    return folder.name([id(digit) for digit in digits], wanted, confirmed)


def written(folder):
    return json.loads((folder.directory / "names.json").read_text())


def named(folder):
    return [
        (individual.name, individual.sightings)
        for individual in folder.overview().individuals
    ]


def test_a_name_takes_the_spelling_it_has_whatever_the_case_unless_typed_exactly(cows):
    for digit in "1234":
        sighting(cows, id(digit), f"2026-10-0{digit}T12:00:00")
    assert name(cows, "1", "Bella") == "Bella"
    assert name(cows, "2", "bella") == "Bella"
    assert cows.names() == ["Bella"]
    (cows.directory / "names.json").write_text(
        json.dumps({"version": 1, "names": {id("1"): "Bella", id("2"): "bella"}})
    )
    assert name(cows, "3", "bella") == "bella"
    assert name(cows, "4", "BELLA") == "Bella"


def test_naming_all_sightings_of_an_individual_renames_it_or_joins_it_with_another(
    cows,
):
    for digit in "1234":
        sighting(cows, id(digit), f"2026-10-0{digit}T12:00:00")
    provide(cows, **{"3": ("412", "agrigate"), "4": ("bella", "person")})
    name(cows, "1", "bella")
    name(cows, "2", "rosie")

    def individual(name):
        return next(i for i in cows.overview().individuals if i.name == name)

    def rename(name, to):
        return cows.name(individual(name).sightings, to, False)

    # A provider gives its name again, so that is no name to rename; what the
    # detector kept of a track a person named is the person's own.
    assert [(i.name, i.provided) for i in cows.overview().individuals] == [
        ("412", True),
        ("bella", False),
        ("rosie", False),
    ]
    # Its own old spelling is no other name to follow; that of another individual is.
    assert rename("bella", "Bella") == "Bella"
    assert rename("Bella", "ROSIE") == "rosie"
    assert individual("rosie").sightings == [id("4"), id("2"), id("1")]
    assert rename("rosie", "412") == "412"
    assert cows.names() == ["412"]


def test_the_overview_shows_the_latest_pictures_counts_days_and_forgets_removed_sightings(
    cows,
):
    ids = [f"{n:032x}" for n in range(14)]
    for n, sighting_id in enumerate(ids):
        sighting(cows, sighting_id, f"2026-10-{n + 1:02d}T12:00:00")
    cows.name(ids, "412", False)
    first = cows.overview().individuals[0]
    assert (len(first.sightings), len(first.shown), first.days) == (14, 12, 14)
    assert first.shown[0].id == ids[-1]
    # A sighting never changes, so what was read of it stays.
    (cows.directory / "sightings" / ids[0] / "sighting.json").write_text("{corrupt")
    assert len(cows.overview().individuals[0].sightings) == 14
    shutil.rmtree(cows.directory / "sightings" / ids[0])
    third = cows.overview().individuals[0]
    assert (len(third.sightings), third.days) == (13, 13)


def test_a_sighting_that_is_gone_cannot_be_named(cows):
    sighting(cows, id("1"), "2026-10-01T12:00:00")
    assert cows.sighting(id("1"))
    shutil.rmtree(cows.directory / "sightings" / id("1"))
    with pytest.raises(Problem, match="sighting_gone"):
        name(cows, "1", "Bella")
    assert not (cows.directory / "names.json").exists()
    with pytest.raises(Problem, match="name_needed"):
        name(cows, "1", "  ")


def test_naming_writes_the_whole_names_file_the_detector_reads_and_a_name_can_come_off(
    cows,
):
    sighting(cows, id("1"), "2026-10-01T12:00:00")
    sighting(cows, id("2"), "2026-10-02T12:00:00")
    sighting(cows, id("3"), "2026-10-02T13:00:00")
    name(cows, "12", "412")
    name(cows, "3", "87")
    assert written(cows) == {
        "version": 1,
        "names": {id("1"): "412", id("2"): "412", id("3"): "87"},
        "confirmed": [],
        "unnamed": [],
        "discarded": [],
    }
    assert named(cows) == [("87", [id("3")]), ("412", [id("2"), id("1")])]
    # A box on the live picture looks up the sighting it shows.
    assert cows.sighting(id("3")).model_dump() == {
        "id": id("3"),
        "seen": datetime(2026, 10, 2, 13).astimezone(),
        "pictures": 1,
        "outlines": [OUTLINE],
        "readings": [],
        "name": "87",
    }
    cows.unname([id("2")])
    assert named(cows) == [("87", [id("3")]), ("412", [id("1")])]


def test_a_yes_to_the_detectors_guess_is_marked_until_the_name_is_typed_or_taken_off(
    cows,
):
    for digit in "123":
        sighting(cows, id(digit), "2026-10-01T12:00:00")
    name(cows, "1", "412")
    name(cows, "23", "412", confirmed=True)
    assert written(cows)["confirmed"] == [id("2"), id("3")]
    name(cows, "2", "87")
    cows.unname([id("3")])
    assert written(cows)["confirmed"] == []


def test_a_providers_name_holds_until_a_person_names_the_sighting_or_takes_it_off(cows):
    for digit in "123":
        sighting(cows, id(digit), "2026-10-01T12:00:00")
    provide(
        cows,
        **{"1": ("412", "agrigate"), "2": ("412", "agrigate"), "3": ("87", "agrigate")},
    )
    assert named(cows) == [("87", [id("3")]), ("412", [id("1"), id("2")])]
    assert cows.sighting(id("3")).name == "87"
    name(cows, "2", "87")
    cows.unname([id("1")])
    assert named(cows) == [("87", [id("2"), id("3")])]
    assert written(cows)["unnamed"] == [id("1")]
    # Its own name taken off again, it has no name: not the provider's either.
    cows.unname([id("2")])
    assert named(cows) == [("87", [id("3")])]
    assert written(cows)["unnamed"] == [id("1"), id("2")]
    name(cows, "1", "412")
    assert written(cows)["unnamed"] == [id("2")]


def test_a_deleted_individual_is_gone_with_every_sighting_under_its_name(cows):
    for digit in "123":
        sighting(cows, id(digit), "2026-10-01T12:00:00")
    provide(cows, **{"1": ("412", "agrigate")})
    name(cows, "2", "412")
    name(cows, "3", "87")
    cows.remove("412")
    assert named(cows) == [("87", [id("3")])]
    assert written(cows)["discarded"] == [id("1"), id("2")]
    cows.remove(None)
    assert named(cows) == []


def test_only_a_sighting_without_a_name_is_thrown_away(cows):
    sighting(cows, id("1"), "2026-10-01T12:00:00")
    sighting(cows, id("2"), "2026-10-01T12:00:00")
    name(cows, "1", "412")
    cows.discard([id("1"), id("2")])
    assert written(cows)["discarded"] == [id("2")]
    assert cows.counts() == (1, 1)


def test_only_existing_sightings_are_shown_and_only_their_pictures(cows):
    sighting(cows, id("1"), "2026-10-01T12:00:00")
    for missing in ["../" + id("1"), id("2")]:
        with pytest.raises(Problem, match="sighting_gone"):
            cows.sighting(missing)
    assert cows.picture(id("1"), "crop-1.jpg").read_text() == "picture"
    for folder, picture in [
        (id("1"), "sighting.json"),
        (id("1"), "../crop-1.jpg"),
        (id("1"), "crop-0.jpg"),
        (id("1"), "read-ear-tag-found.jpg"),
        ("..", "crop-1.jpg"),
    ]:
        with pytest.raises(Problem, match="sighting_gone"):
            cows.picture(folder, picture)


def test_a_sighting_carries_what_a_reader_was_sure_of(cows):
    sighting(cows, id("1"), "2026-10-01T12:00:00")
    file = cows.directory / "sightings" / id("1") / "reads.json"

    def reads(readers):
        file.write_text(json.dumps({"version": 1, "readers": readers}))

    reads({"ear-tag": {"name": None, "box": None, "crops": []}})
    assert cows.sighting(id("1")).readings == []
    reads(
        {
            "ear-tag": {"name": "5359", "box": [40, 34, 70, 84], "crops": []},
            "collar": {"name": None, "box": None, "crops": []},
        }
    )
    assert [r.model_dump() for r in cows.sighting(id("1")).readings] == [
        {"reader": "ear-tag", "name": "5359", "box": (40, 34, 70, 84)}
    ]


def test_tallies_are_read_as_the_detector_wrote_them(cows):
    assert cows.tallies() == {}
    places = {"barn": {"Robot 1": {"left": 8, "named": 6}}}
    (cows.directory / "places.json").write_text(
        json.dumps({"version": 1, "places": places})
    )
    assert {
        c: {p: t.model_dump() for p, t in v.items()} for c, v in cows.tallies().items()
    } == places


def test_the_overview_tells_who_is_where_now_and_who_was_seen_where_last(cows):
    sighting(cows, id("1"), "2026-12-06T08:00:00")
    name(cows, "1", "15")
    seen = {
        "threshold": 0.24,
        "cameras": {
            "barn": {"updated": "2026-12-06T09:30:00", "names": ["15"], "unnamed": 2},
            "yard": {"updated": "2026-12-06T09:00:00", "names": ["15"], "unnamed": 0},
        },
        "last": {"15": {"camera": "barn", "seen": "2026-12-06T09:30:00"}},
    }
    (cows.directory / "seen.json").write_text(json.dumps(seen))
    overview = cows.overview(datetime(2026, 12, 6, 9, 31).astimezone())
    assert [camera.model_dump() for camera in overview.cameras] == [
        {"camera": "barn", "names": ["15"], "unnamed": 2}
    ]
    [one] = overview.individuals
    assert (one.last.camera, one.last.at.hour) == ("barn", 9)
    assert overview.only_suggested is None


def test_everyone_with_a_name_can_be_looked_for_also_without_pictures(cows):
    assert cows.everyone() == []
    for digit, wanted in [("1", "15"), ("2", "9"), ("3", "Bella")]:
        sighting(cows, id(digit), "2026-12-06T08:00:00")
        name(cows, digit, wanted)
    now = datetime.now().isoformat()
    seen = {
        "cameras": {
            "barn": {"updated": now, "names": ["15", "412"]},
            "yard": {"updated": "2026-12-06T09:00:00", "names": ["233"]},
        },
        "last": {
            "9": {"camera": "yard", "seen": "2026-12-06T09:00:00"},
            "15": {"camera": "barn", "seen": now},
            "233": {"camera": "yard", "seen": "2026-12-06T09:00:00"},
            "412": {"camera": "barn", "seen": now},
        },
    }
    (cows.directory / "seen.json").write_text(json.dumps(seen))
    assert [(o.name, o.last and o.last.camera) for o in cows.everyone()] == [
        ("9", "yard"),
        ("15", "barn"),
        ("412", "barn"),
        ("Bella", None),
    ]


def test_names_are_only_suggested_until_there_are_pictures_enough(cows):
    def suggested(threshold=None, **gray):
        value = {"threshold": threshold, **gray}
        (cows.directory / "seen.json").write_text(json.dumps(value))
        return cows.overview().only_suggested

    assert suggested() is None, "nobody has a name yet"
    sighting(cows, id("1"), "2026-12-06T08:00:00")
    name(cows, "1", "15")
    assert suggested() == "always"
    assert suggested(gray={"threshold": 0.3}) == "by_day"
    assert suggested(0.24, gray={"threshold": None}) == "at_night"
    assert suggested(0.24) is None


def test_a_place_is_taken_out_of_the_exits_to_have_its_exit_found_again(cows):
    cows.find_again("barn", "Robot 1")
    finding = {
        "columns": 32,
        "rows": 18,
        "exit": [0.45, 0.4],
        "seen": [0.45, 0.4],
        "times": 2,
        "let_outs": [],
    }
    exits = {
        "barn": {
            "Robot 1": finding,
            "Robot 2": {**finding, "exit": None, "seen": None, "times": 0},
        }
    }
    file = cows.directory / "exits.json"
    file.write_text(json.dumps({"version": 1, "exits": exits}))
    assert set(cows.exits().exits["barn"]) == {"Robot 1", "Robot 2"}
    cows.find_again("barn", "Robot 1")
    cows.find_again("yard", "Robot 1")
    assert list(json.loads(file.read_text())["exits"]["barn"]) == ["Robot 2"]


def test_counts_are_of_existing_sightings_named_or_not(cows):
    assert cows.counts() == (0, 0)
    for digit in "123":
        sighting(cows, id(digit), "2026-12-06T08:00:00")
    (cows.directory / "sightings" / ".pending").mkdir()
    name(cows, "1", "Bella")
    provide(cows, **{"2": ("Clara", "agrigate"), "9": ("Ghost", "agrigate")})
    assert cows.counts() == (2, 1)


def test_each_kind_has_its_own_names_and_a_recording_goes_by_those_of_its_kind(
    individuals, cows
):
    goats = individuals.of("goat")
    assert [folder.kind for folder in individuals.all()] == ["cow"]
    sighting(cows, id("1"), "2026-12-06T08:00:00")
    sighting(goats, id("2"), "2026-12-06T09:00:00")
    sighting(cows, id("3"), "2026-12-06T09:00:00")
    sighting(cows, id("4"), "2026-12-06T09:00:00")
    name(cows, "1", "412")
    name(goats, "2", "412")
    name(goats, "2", "87")
    name(cows, "4", "Deleted")
    cows.remove("Deleted")
    assert (cows.names(), goats.names()) == (["412"], ["87"])

    def recorded(kind, digit, name=None):
        return IndividualMetadata(
            track=1, label=kind, kind=kind, sighting=id(digit), name=name, candidates=[]
        )

    name_of = individuals.name_of()
    assert name_of(recorded("cow", "1")) == "412"
    assert name_of(recorded("goat", "2")) == "87"
    assert name_of(recorded("goat", "1")) is None
    assert name_of(recorded("sheep", "1")) is None
    # Without a name now, it is called what the recording says; one thrown away is nobody.
    assert name_of(recorded("cow", "3", "15")) == "15"
    assert name_of(recorded("cow", "4", "Deleted")) is None
    assert name_of(recorded("cow", "5", "15")) is None
    with pytest.raises(Problem, match="kind_gone"):
        individuals.of("../cow")


def test_a_doubted_name_is_asked_about_and_trains_nothing_until_a_person_looked(
    cows,
):
    for digit in "123":
        sighting(cows, id(digit), "2026-12-06T08:00:00")
    provide(
        cows,
        **{"1": ("45", "agrigate"), "2": ("45", "agrigate"), "3": ("12", "agrigate")},
    )
    suspects = [{"id": id("1"), "given": "45", "suggested": "12"}]
    (cows.directory / "seen.json").write_text(
        json.dumps({"version": 1, "suspects": suspects})
    )
    assert [(s.given, s.suggested, s.sighting.id) for s in cows.overview().doubts] == [
        ("45", "12", id("1"))
    ]
    assert [n.file.id for n in cows.named()] == [id("2"), id("3")]
    name(cows, "1", "45")
    assert cows.overview().doubts == []
    assert [n.file.id for n in cows.named()] == [id("1"), id("2"), id("3")]
