"""A made-up barn for the individuals tests: cows are boxes of one colour, and
the test model embeds a picture's mean colour."""

import json
from datetime import datetime, timedelta
from itertools import count

import cv2
import numpy as np

from aidetector.adapters.individuals.crops import to_gray
from aidetector.adapters.individuals.embedding import EmbeddingModel, model_key
from aidetector.adapters.individuals.readers import TextReader
from aidetector.adapters.individuals.records import Given, SightingRecord
from aidetector.adapters.individuals.register import Register
from aidetector.adapters.individuals.scoring import NamedSighting
from aidetector.application.ports import camera_id
from aidetector.configuration import IndividualsConfig
from aidetector.domain.models import BoundingBox, DetectionEvent, Observation
from tests.support.individuals import READER_RULES, cow
from tests.support.onnx_model import (
    light_words,
    write_embedding_model,
    write_reader_model,
)

SOURCE = "rtsp://camera.invalid/stream"
OTHER = "rtsp://camera.invalid/other"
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


def watch(identifier, seconds, cows, source=SOURCE, day=1, **how):
    """Observe cows once a second, during `seconds` (a range, or as many from
    the first), letting the models finish in between. `cows` may tell them by
    the second."""
    for second in range(seconds) if isinstance(seconds, int) else seconds:
        here = cows(second) if callable(cows) else cows
        identifier.observe(source, picture(second, here, day, **how))
        identifier.register.flush()


def event(seconds, cows=(), source=SOURCE, day=1, **how):
    return DetectionEvent(
        source, tuple(picture(second, cows, day, **how) for second in seconds)
    )


def who(identifier, track, source=SOURCE):
    """Who a track is by the latest names, once every threshold is set."""
    identifier.register.known(latest=True)
    identifier.register.flush()
    return identifier.identity(source, track)


def called(identifier, track, source=SOURCE):
    individual = who(identifier, track, source)
    assert individual is not None
    return individual.name


def register_of(
    folder,
    metadata=None,
    tags="",
    recognising=True,
    readers=None,
    carrier=None,
    recorded=frozenset,
    **settings,
):
    """A register in a folder, with the numbers of the Cow preset but for
    `settings`, and with readers that read `tags` when those are given."""
    folder.mkdir(exist_ok=True)
    path = folder / ("model.onnx" if metadata is None else "other.onnx")
    write_embedding_model(path, metadata=metadata)
    if tags:
        reader = write_reader_model(folder, tags)
        read = {"finder": "words.pt", "reader": reader} | READER_RULES
        settings["providers"] = {
            "readers": {
                name: read | changes
                for name, changes in (readers or {"ear-tag": {}}).items()
            }
        }
    # Like the public model the Cow preset names, the likeness model takes
    # pictures of any size and gives an embedding per token.
    likeness = str(folder / "likeness.onnx")
    write_embedding_model(likeness, size=None)
    individuals = cow(model=str(path) if recognising else None, **settings)
    individuals["pictures"]["model"] = likeness
    config = IndividualsConfig(**individuals)
    return Register(
        folder / "individuals",
        EmbeddingModel(str(path), model_key(str(path))) if recognising else None,
        EmbeddingModel(
            likeness, model_key(likeness), config.pictures.size, processor=True
        ),
        config,
        {
            name: TextReader(rules, light_words, rules.reader, carrier)
            for name, rules in config.providers.readers.items()
        },
        recorded,
    )


def coat(colour, size=60):
    return np.full((size, size, 3), COATS.get(colour, colour), np.uint8)


def keep(
    register, name, colour, seen=None, by="robot", infrared=False, confirmed=False
):
    """Save a sighting of one picture of a colour, under a name if any."""
    shown = to_gray(coat(colour)) if infrared else coat(colour)
    number = next(_numbers)
    record = SightingRecord(
        id=f"{number:032x}",
        camera=camera_id(SOURCE),
        label="cow",
        track=number,
        seen=(seen or at(0)).isoformat(),
        crops=1,
        monochrome=infrared,
    )
    given = None if name is None else Given(name=name, by=by, confirmed=confirmed)
    vectors = None if register.model is None else register.same([shown])
    register.save(record, [shown], vectors, given)
    return record.id


def herd(register, days=(20, 21)):
    """Every coat under its name on a few days before the first."""
    for day in days:
        for name in COATS:
            keep(register, name, name, datetime(2026, 9, day, 12))


def say(register, names=None, **lists):
    """What a person said on the Identities page."""
    register.directory.mkdir(parents=True, exist_ok=True)
    (register.directory / "names.json").write_text(
        json.dumps({"version": 1, "names": names or {}, **lists}), encoding="utf-8"
    )


def content(register, name):
    return json.loads((register.directory / name).read_text(encoding="utf-8"))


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
    return SightingRecord.model_validate_json(
        (register.sightings / sighting / "sighting.json").read_text(encoding="utf-8")
    )


def records(register, by="robot"):
    return [record(register, sighting) for sighting in provided(register, by)]


def saved(register):
    return {
        folder.name
        for folder in register.sightings.glob("*")
        if not folder.name.startswith(".")
    }


def pictures(register, individual):
    folder = register.sightings / individual.sighting
    return [
        cv2.imread(str(folder / f"crop-{index}.jpg"))
        for index in range(1, len(list(folder.glob("crop-*.jpg"))) + 1)
    ]


def direction(*values):
    """An embedding that points one way."""
    vector = np.asarray(values, np.float32)
    return vector / np.linalg.norm(vector)


def embedded(name, day, *vectors):
    """A named sighting as galleries compare it, with made-up embeddings."""
    return NamedSighting(
        f"{name} on day {day}", name, f"2026-10-{day:02d}", np.stack(vectors)
    )
