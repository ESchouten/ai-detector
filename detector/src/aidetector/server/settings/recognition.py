"""Changes to how the individuals of a kind are followed and recognised."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Literal

from aidetector.configuration.common import Point
from aidetector.configuration.detectors import WatchedConfig
from aidetector.server.problems import Problem
from aidetector.server.settings.cameras import camera
from aidetector.server.settings.following import (
    Choice,
    as_followed,
    brought_detector,
    follow_kind,
    stop_following,
)
from aidetector.server.settings.model import Settings, changed
from aidetector.server.settings.presets import IdentityPreset

type Exit = Point | Literal["auto"]
"""Where in the picture one comes out of a place, or to find that by itself."""


def cameras_following(settings: Settings, kind: str) -> list[str]:
    """The cameras on which a kind is followed: those of the detectors that
    follow and outline, unless they are about another kind."""
    following = {
        id
        for detector in settings.detectors.values()
        if detector.follows_individuals and detector.kind in {None, kind}
        for id in detector.cameras
    }
    return [id for id in settings.cameras if id in following]


def save_following(
    settings: Settings,
    choice: Choice,
    preset: IdentityPreset,
    watched: Mapping[str, WatchedConfig] | None,
) -> Settings:
    """Follows a kind as a person chose; `watched` None leaves the cameras."""
    for id in watched or {}:
        camera(settings, id)
    if not choice.auto_update:
        preset = as_followed(settings, preset, choice.file)
    return follow_kind(settings, choice, preset, watched)


def recognise_on(
    settings: Settings, id: str, preset: IdentityPreset, chosen: Sequence[str]
) -> Settings:
    """Recognises a kind on these cameras and no others, as setup asks."""
    for name in chosen:
        camera(settings, name)
    if not chosen:
        return stop_following(settings, preset.kind)
    brought = brought_detector(settings, preset.kind)
    present = settings.detectors[brought].cameras if brought else {}
    watched = {name: present.get(name, WatchedConfig()) for name in chosen}
    if not brought:
        return follow_kind(settings, Choice(id), preset, watched)
    detector = changed(settings.detectors[brought], cameras=watched)
    return settings.having(detectors={**settings.detectors, brought: detector})


# ---- the places of an outside system ----------------------------------------------------


def mark_place(settings: Settings, id: str, place: str, exit: Exit | None) -> Settings:
    """Where one comes out of a place of Agrigate in a camera's picture; None
    when the camera does not see it."""
    saved = camera(settings, id)
    marks = {k: v for k, v in saved.exits.get("agrigate", {}).items() if k != place}
    if exit is not None:
        marks[place] = exit
    exits = {"agrigate": marks} if marks else {}
    marked = changed(saved, exits=exits)
    return settings.having(cameras={**settings.cameras, id: marked})


# ---- readers of the name one carries ----------------------------------------------------


def _readers(settings: Settings, kind: str) -> list[str]:
    followed = settings.individuals.get(kind)
    return list(followed.readers) if followed else []


def cameras_reading(settings: Settings, kind: str) -> list[str] | None:
    """The cameras on which every reader of a kind reads; None without a reader."""
    readers = _readers(settings, kind)
    if not readers:
        return None
    return [
        id
        for id in cameras_following(settings, kind)
        if set(readers) <= set(settings.cameras[id].readers)
    ]


def read_on(settings: Settings, kind: str, chosen: Collection[str]) -> Settings:
    """Every reader of a kind reads on these of the cameras it is followed on,
    and on no other."""
    for id in chosen:
        camera(settings, id)
    readers = _readers(settings, kind)
    if not readers:
        raise Problem("no_reader", status=409)
    reading = set(chosen) & set(cameras_following(settings, kind))
    cameras = {}
    for id, saved in settings.cameras.items():
        others = tuple(name for name in saved.readers if name not in readers)
        reads = (*others, *readers) if id in reading else others
        cameras[id] = changed(saved, readers=reads)
    return settings.having(cameras=cameras)
