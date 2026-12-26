"""A made-up barn for the individuals tests: cows are boxes of one colour, and
the test model embeds a picture's mean colour."""

import json
from datetime import datetime, timedelta
from itertools import count

import cv2
import numpy as np

from aidetector.adapters.embedding import EmbeddingModel, model_key
from aidetector.adapters.individuals.crops import to_gray
from aidetector.adapters.individuals.follower import Follower, Watched
from aidetector.adapters.individuals.readers import TextReader
from aidetector.adapters.individuals.register import Register
from aidetector.configuration.individuals import IndividualsConfig, ReaderConfig
from aidetector.contract.individuals import Given, SightingFile
from aidetector.domain.models import BoundingBox, DetectionEvent, Observation
from aidetector.individuals.places import ProviderPlace
from tests.support.individuals import READER_RULES, cow
from tests.support.onnx_model import (
    light_words,
    write_embedding_model,
    write_reader_model,
)

SOURCE = "stall"
OTHER = "barn"
THIRD = "yard"
# BGR coat colours stand in for coat patterns.
COATS = {"412": (0, 0, 255), "233": (0, 255, 0), "87": (255, 0, 0), "15": (0, 255, 255)}
# 412 from her other side: the test model finds it like her, and unlike enough
# to be new.
TURNED = (0, 128, 255)
# A look the test model finds like her on her own track, and not like enough
# for a new track to be her.
FADED = (0, 210, 255)
PLACES = [
    (20, 40, 80, 100),
    (100, 40, 160, 100),
    (180, 40, 240, 100),
    (250, 40, 310, 100),
]
# A camera's picture by day has colour; one without is taken for infrared.
BARN = (110, 128, 146)
PRESET = IndividualsConfig(**cow())
_numbers = count(1)


def at(second, day=1):
    return datetime(2026, 10, day, 12) + timedelta(seconds=second)


def picture(second, cows, day=1, label="cow", infrared=False):
    """An observation of cows, each a track, a coat and a box, and outlined as
    its box unless a fourth item says how."""
    image = np.full((240, 320, 3), BARN, np.uint8)
    boxes = []
    for track, coat, (x1, y1, x2, y2), *outline in cows:
        image[y1:y2, x1:x2] = COATS.get(coat, coat)
        around = outline[0] if outline else ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
        boxes.append(BoundingBox(x1, y1, x2, y2, label, 0.9, track, around))
    if infrared:
        image = to_gray(image)
    return Observation(at(second, day), image, {label: 0.9}, tuple(boxes))


def watch(follower, seconds, cows, source=SOURCE, day=1, **how):
    """Observe cows once a second, during `seconds` (a range, or as many from
    the first), letting the models finish in between. `cows` may tell them by
    the second."""
    for second in range(seconds) if isinstance(seconds, int) else seconds:
        here = cows(second) if callable(cows) else cows
        follower.observe(source, picture(second, here, day, **how))
        follower.flush()


def event(seconds, cows=(), source=SOURCE, day=1, **how):
    return DetectionEvent(
        source, tuple(picture(second, cows, day, **how) for second in seconds)
    )


def who(follower, track, source=SOURCE):
    """Who a track is by the latest names, once every threshold is set."""
    follower.identity(source, track)
    follower.flush()
    return follower.identity(source, track)


def called(follower, track, source=SOURCE):
    individual = who(follower, track, source)
    assert individual is not None
    return individual.name


def register_of(
    folder,
    metadata=None,
    recognising=True,
    recorded=frozenset,
    precision=PRESET.precision,
    version="1.0",
):
    """A register in a folder, with the numbers of the Cow preset."""
    folder.mkdir(exist_ok=True)
    path = folder / ("model.onnx" if metadata is None else "other.onnx")
    write_embedding_model(path, metadata=metadata)
    # Like the public model the Cow preset names, the likeness model takes
    # pictures of any size and gives an embedding per token.
    likeness = str(folder / "likeness.onnx")
    write_embedding_model(likeness, size=None)
    return Register(
        folder / "individuals",
        EmbeddingModel(str(path), model_key(str(path))) if recognising else None,
        EmbeddingModel(
            likeness, model_key(likeness), PRESET.pictures.size, processor=True
        ),
        precision,
        version,
        recorded,
    )


def readers_of(folder, tags, readers=None, carrier=str):
    """Readers that read `tags` wherever they look: one of ear tags, or those
    that `readers` names, each with what differs from it."""
    reader = write_reader_model(folder, tags)
    files = {"finder": "words.pt", "reader": reader}
    return {
        name: TextReader(
            ReaderConfig(**files | READER_RULES | rules), light_words, reader, carrier
        )
        for name, rules in (readers or {"ear-tag": {}}).items()
    }


def follower_of(
    register, places=(), readers=None, kind="cow", floors=None, maps=None, **settings
):
    """Who follows the cows on every camera of the barn, with the numbers of the
    Cow preset but for `settings`: the `places` are on the first camera, and so
    are the `readers`."""
    return Follower(
        kind,
        IndividualsConfig(**cow(**settings)),
        register,
        {SOURCE: Watched(places, readers or {}), OTHER: Watched(), THIRD: Watched()},
        floors,
        maps,
    )


# A robot's exit, inside PLACES[0].
EXIT = (0.14, 0.29)


class Robot:
    """A robot that lets out whom it is told, when it is told."""

    name = "robot"

    def __init__(self, *outs):
        # What it said, as when in the first day, who and what for.
        self.outs = [(at(second), name, kind) for second, name, kind in outs]

    def lets_out(self, second, name, kind="visit_ended"):
        self.outs.append((at(second), name, kind))

    def named(self, place, after, until):
        return None

    def serving(self, place, at):
        return False

    def left(self, place, after):
        return [out for out in self.outs if out[0] > after]

    def identified(self, place, after):
        return None


def at_robot(register, robot, **others):
    place = ProviderPlace("Robot 1", robot, PRESET.places.departure, EXIT)
    return follower_of(register, [place], **others)


def coat(colour, size=60):
    return np.full((size, size, 3), COATS.get(colour, colour), np.uint8)


def keep(
    register, name, colour, seen=None, by="robot", infrared=False, confirmed=False
):
    """Save a sighting of one picture of a colour, under a name if any."""
    shown = to_gray(coat(colour)) if infrared else coat(colour)
    number = next(_numbers)
    record = SightingFile(
        id=f"{number:032x}",
        camera=SOURCE,
        label="cow",
        track=number,
        seen=(seen or at(0)).isoformat(),
        crops=1,
        monochrome=infrared,
    )
    given = None if name is None else Given(name=name, by=by, confirmed=confirmed)
    sightings = register.sightings
    vectors = None if sightings.model is None else sightings.same([shown])
    register.save(record, [shown], vectors, given)
    return record.id


def herd(register, days=(20, 21)):
    """Every coat under its name on a few days before the first."""
    for day in days:
        for name in COATS:
            keep(register, name, name, datetime(2026, 9, day, 12))


def say(register, names=None, **lists):
    """What a person said on the Identities page."""
    register.folder.path.mkdir(parents=True, exist_ok=True)
    (register.folder.path / "names.json").write_text(
        json.dumps({"version": 1, "names": names or {}, **lists}), encoding="utf-8"
    )


def content(register, name):
    return json.loads((register.folder.path / name).read_text(encoding="utf-8"))


def provided(register, by="robot"):
    """The sightings kept under a name that `by` gave, with those names."""
    try:
        names = content(register, "provided.json")["names"]
    except FileNotFoundError:
        return {}
    return {
        sighting: given["name"]
        for sighting, given in names.items()
        if given["by"] == by
    }


def record(register, sighting):
    return SightingFile.model_validate_json(
        (register.sightings.directory / sighting / "sighting.json").read_text(
            encoding="utf-8"
        )
    )


def records(register, by="robot"):
    return [record(register, sighting) for sighting in provided(register, by)]


def saved(register):
    return {
        folder.name
        for folder in register.sightings.directory.glob("*")
        if not folder.name.startswith(".")
    }


def pictures(register, individual):
    folder = register.sightings.directory / individual.sighting
    return [
        cv2.imread(str(folder / f"crop-{index}.jpg"))
        for index in range(1, len(list(folder.glob("crop-*.jpg"))) + 1)
    ]
