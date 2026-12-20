"""Shared fixtures and synthetic helpers for individuals adapter tests."""

import json
from dataclasses import replace
from datetime import datetime, timedelta

import cv2
import numpy as np

from aidetector.adapters.individuals import crops as crops_module
from aidetector.adapters.individuals.embedding import EmbeddingModel, model_key
from aidetector.adapters.individuals.readers import TextReader
from aidetector.adapters.individuals.records import (
    Given,
    SightingRecord,
)
from aidetector.adapters.individuals.register import Register
from aidetector.configuration import (
    DepartureConfig,
    IndividualsConfig,
)
from aidetector.domain.models import BoundingBox, DetectionEvent, Observation
from tests.support.individuals import READER_RULES, cow
from tests.support.onnx_model import (
    light_words,
    write_embedding_model,
    write_reader_model,
)

SOURCE = "rtsp://camera.invalid/stream"


# BGR coat colours stand in for coat patterns: the test model embeds mean colour.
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


def observation(day, second, cows, label="cow", half=False):
    """Cows as coloured boxes, each outlined as its left half with `half`."""
    image = np.full((240, 320, 3), BARN, np.uint8)
    boxes = []
    for track, coat, (x1, y1, x2, y2) in cows:
        image[y1:y2, x1:x2] = COATS.get(coat, coat)
        middle = (x1 + x2) // 2 - 1
        outline = ((x1, y1), (middle, y1), (middle, y2 - 1), (x1, y2 - 1))
        boxes.append(
            BoundingBox(x1, y1, x2, y2, label, 0.9, track, outline if half else ())
        )
    return Observation(
        datetime(2026, 10, day, 12, 0, second), image, {"cow": 0.9}, tuple(boxes)
    )


def outlined(obs: Observation) -> Observation:
    """Attach each box's full rectangle as its segmentation outline."""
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


def event(day, cows, frames=3, label="cow"):
    return DetectionEvent(
        SOURCE, tuple(observation(day, second, cows, label) for second in range(frames))
    )


def register_of(
    tmp_path,
    metadata=None,
    tags="",
    recognising=True,
    readers=None,
    carrier=None,
    recorded=None,
    **settings,
):
    path = tmp_path / ("model.onnx" if metadata is None else "other.onnx")
    write_embedding_model(path, metadata=metadata)
    model = EmbeddingModel(str(path), model_key(str(path))) if recognising else None
    if tags:
        reader = write_reader_model(tmp_path, tags)
        read = {"finder": "words.pt", "reader": reader} | READER_RULES
        settings["providers"] = {
            "readers": {
                name: read | changes
                for name, changes in (readers or {"ear-tag": {}}).items()
            }
        }
    # Like the public model the Cow preset names, the likeness model takes
    # pictures of any size and gives an embedding per token.
    likeness = str(tmp_path / "likeness.onnx")
    write_embedding_model(likeness, size=None)
    individuals = cow(model=str(path) if recognising else None, **settings)
    individuals["pictures"]["model"] = likeness
    config = IndividualsConfig(**individuals)
    return Register(
        tmp_path / "individuals",
        model,
        EmbeddingModel(
            likeness, model_key(likeness), config.pictures.size, processor=True
        ),
        config,
        {
            name: TextReader(rules, light_words, rules.reader, carrier)
            for name, rules in config.providers.readers.items()
        },
        recorded=recorded,
    )


def name(register, names, confirmed=()):
    (register.directory / "names.json").write_text(
        json.dumps({"version": 1, "names": names, "confirmed": list(confirmed)}),
        encoding="utf-8",
    )


def whole_register():
    return [(track, coat, PLACES[track - 1]) for track, coat in enumerate(COATS, 1)]


def pictures(register, individual):
    folder = register.sightings / individual.sighting
    return [
        cv2.imread(str(folder / f"crop-{index}.jpg"))
        for index in range(1, len(list(folder.glob("crop-*.jpg"))) + 1)
    ]


def watch(identifier, seconds, cows, start=0):
    """Observe cows once a second, as live detection does."""
    for second in range(start, start + seconds):
        identifier.observe(SOURCE, observation(1, second, cows))


def later(register, individual):
    [stored] = (register.sightings / individual.sighting).glob("later-*.npy")
    return np.load(stored)


WHITE, GREY = (255, 255, 255), (190, 190, 190)


# A cow, with the number on her tag in the corner of her box.
COW, TAG = (60, 40, 260, 200), (70, 50, 130, 70)


def watch_tagged(
    identifier, seconds, colour=WHITE, outline=(), start=0, tag=TAG, beside=()
):
    """Observe one tagged cow once a second, with other cows `beside` her,
    letting the models finish."""
    for second in range(start, start + seconds):
        seen = observation(1, second, [(1, "412", COW), *beside])
        x1, y1, x2, y2 = tag
        seen.image[y1:y2, x1:x2] = colour
        box, *others = seen.boxes
        tagged = replace(seen, boxes=(replace(box, outline=outline), *others))
        identifier.observe(SOURCE, tagged)
        identifier.register.flush()


DEPARTURE = DepartureConfig(**cow()["providers"]["departure"])


def _exit_observation(day, second, cows, half=False):
    obs = observation(day, second, cows, half=half)
    return obs if half else outlined(obs)


def visit(identifier, day, track, coat, beside=()):
    """A cow steps over the robot's exit at second 4, walks to PLACES[1] and is
    in view until second 10, from the ninth with `beside` in the picture; then
    nobody is seen for a while."""
    identifier.observe(SOURCE, observation(day, 0, []))
    identifier.observe(SOURCE, _exit_observation(day, 4, [(track, coat, PLACES[0])]))
    for second in range(5, 11):
        cows = [(track, coat, PLACES[1]), *(beside if second > 8 else ())]
        identifier.observe(SOURCE, _exit_observation(day, second, cows))
    for second in range(11, 23):
        identifier.observe(SOURCE, observation(day, second, []))
    identifier.register.flush()


def provided(register, by="robot"):
    """The sightings kept under a name that `by` gave, with those names."""
    names = json.loads((register.directory / "provided.json").read_text())["names"]
    return {
        sighting: given["name"]
        for sighting, given in names.items()
        if given["by"] == by
    }


def _quadrant_event(day, hour, entries, *, monochrome=False):
    """Build an event whose boxes carry distinct bright quadrants so a quadrant
    model separates them in both colour and monochrome infrared."""
    bg = (40, 40, 40) if monochrome else BARN
    frames = []
    for second in range(3):
        image = np.full((240, 320, 3), bg, np.uint8)
        boxes = []
        for track, quad, (x1, y1, x2, y2) in entries:
            image[y1:y2, x1:x2] = (35, 35, 35) if monochrome else (35, 45, 55)
            mx, my = (x1 + x2) // 2, (y1 + y2) // 2
            qx1, qx2 = (x1, mx) if quad % 2 == 0 else (mx, x2)
            qy1, qy2 = (y1, my) if quad < 2 else (my, y2)
            image[qy1:qy2, qx1:qx2] = (230, 230, 230) if monochrome else (210, 225, 240)
            boxes.append(BoundingBox(x1, y1, x2, y2, "cow", 0.9, track))
        frames.append(
            Observation(
                datetime(2026, 10, day, hour, 0, second),
                image,
                {"cow": 0.9},
                tuple(boxes),
            )
        )
    return DetectionEvent(SOURCE, tuple(frames))


class _QuadrantModel:
    key = "quad-v1"
    providers = ("CPUExecutionProvider",)

    def embed(self, images):
        rows = []
        for img in images:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape
            vec = np.asarray(
                [
                    gray[: h // 2, : w // 2].mean(),
                    gray[: h // 2, w // 2 :].mean(),
                    gray[h // 2 :, : w // 2].mean(),
                    gray[h // 2 :, w // 2 :].mean(),
                ],
                np.float32,
            )
            rows.append(vec / max(float(np.linalg.norm(vec)), 1e-6))
        return np.stack(rows)


def _done_sighting(sid: str, vectors: np.ndarray, *, whole: bool = True) -> object:
    from concurrent.futures import Future

    future: Future[crops_module.Sighting | None] = Future()
    future.set_result(
        crops_module.Sighting(sid, vectors, monochrome=False, whole=whole)
    )
    return future


def _observe_span(identifier, start, seconds, cows, *, mono=False):
    for offset in seconds:
        obs = observation(1, 0, cows)
        if mono:
            gray = cv2.cvtColor(obs.image, cv2.COLOR_BGR2GRAY)
            image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            obs = replace(obs, image=image)
        identifier.observe(SOURCE, replace(obs, date=start + timedelta(seconds=offset)))


def _write_names(register, names=None, *, unnamed=(), discarded=()):
    payload = {
        "version": 1,
        "names": names or {},
        "unnamed": list(unnamed),
        "discarded": list(discarded),
    }
    (register.directory / "names.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    register._richer += 1


def _seed_high_threshold(register, *, threshold=0.95):
    assert register.model is not None
    for sid, coat, nm in (("1" * 32, "412", "412"), ("2" * 32, "233", "233")):
        patch = np.full((60, 60, 3), COATS[coat], np.uint8)
        rec = SightingRecord(
            id=sid,
            camera="a" * 12,
            label="cow",
            track=1,
            seen="2026-10-01T10:00:00",
            crops=1,
            monochrome=False,
        )
        register.save(
            rec, [patch], register.model.embed([patch]), Given(name=nm, by="person")
        )
    with register._lock:
        register._known = replace(register._refresh(), threshold=threshold)
