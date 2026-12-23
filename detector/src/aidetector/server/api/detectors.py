"""Detectors, the presets they are made from, and what setup does on each camera."""

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from aidetector.server.api.common import The
from aidetector.server.kinds import KINDS, kind_of_preset
from aidetector.server.problems import Problem
from aidetector.server.settings import edits
from aidetector.server.settings.presets import (
    choices,
    detector_models,
    downloadable,
    followed_kind,
    from_preset,
    identity_models,
)

router = APIRouter(tags=["detectors"])


class Choice(BaseModel):
    id: str
    modes: list[str]
    kind: str | None
    """The kind of individuals it is about, if any."""


@router.get("/presets/detectors")
def presets(server: The) -> list[Choice]:
    return [
        Choice(id=c.id, modes=list(c.modes), kind=kind_of_preset(c.id))
        for c in choices(p.id for p in server.presets.detectors())
    ]


@router.get("/presets/detectors/{id}")
def preset(id: str, server: The, mode: str | None = None) -> dict[str, Any]:
    """The detector a preset gives in one of its modes, which follows it from then on."""
    return from_preset(server.presets.detector(id, mode), id, mode)


@router.get("/detectors")
async def detectors(server: The) -> list[dict[str, Any]]:
    """The saved detectors; `identity` marks one an identity preset brought."""
    settings = await server.read()
    return [
        {"id": id, **detector, "identity": followed_kind(settings, id) is not None}
        for id, detector in settings["detectors"].items()
    ]


class Saved(BaseModel):
    id: str


async def _save(server, id: str | None, detector: dict[str, Any]) -> Saved:
    if (preset := detector.get("preset")) and not await downloadable(
        server.client, server.paths.data, detector_models(detector)
    ):
        raise Problem("model_unavailable", status=503, preset=preset.get("id"))
    presets = server.presets.valid_detectors()
    return Saved(
        id=await server.update(lambda s: edits.save_detector(s, id, detector, presets))
    )


@router.post("/detectors")
async def add(detector: dict[str, Any], server: The) -> Saved:
    return await _save(server, None, detector)


@router.put("/detectors/{id}")
async def change(id: str, detector: dict[str, Any], server: The) -> Saved:
    return await _save(server, id, detector)


@router.delete("/detectors/{id}", status_code=204)
async def delete(id: str, server: The) -> None:
    await server.update(lambda s: edits.delete_detector(s, id))


# ---- setup --------------------------------------------------------------------------------


class Task(BaseModel):
    """Something setup offers to do on cameras, and the cameras it is done on."""

    id: str
    kind: str
    preset: str
    identity: bool
    cameras: list[str]


def _preset(server, preset: str, identity: bool):
    if identity:
        found = [
            p
            for p in server.presets.valid_identities()
            if p.id == preset and p.detector
        ]
    else:
        found = [p for p in server.presets.valid_detectors() if p.id == preset]
    return found[0] if found else None


@router.get("/setup/tasks")
async def tasks(server: The) -> list[Task]:
    settings = await server.read()
    offered = []
    for kind, known in KINDS.items():
        for task in known.tasks:
            preset = _preset(server, task.preset, task.identity)
            if preset is None:
                continue
            cameras = (
                edits.cameras_recognising(settings, preset.kind)
                if task.identity
                else edits.cameras_detecting(settings, preset.id)
            )
            offered.append(
                Task(
                    id=task.id,
                    kind=kind,
                    preset=task.preset,
                    identity=task.identity,
                    cameras=cameras,
                )
            )
    return offered


class TaskChoice(BaseModel):
    preset: str
    identity: bool = False
    cameras: list[str]


@router.put("/setup/tasks", status_code=204)
async def save_tasks(chosen: list[TaskChoice], server: The) -> None:
    settings = await server.read()
    found = []
    for task in chosen:
        preset = _preset(server, task.preset, task.identity)
        if preset is None:
            raise Problem("preset_gone", status=404)
        models = (
            [*identity_models(preset.individuals), *detector_models(preset.detector)]
            if task.identity
            else detector_models(preset.detector)
        )
        starts = not (
            edits.cameras_recognising(settings, preset.kind) if task.identity else []
        )
        if (
            task.cameras
            and starts
            and not await downloadable(server.client, server.paths.data, models)
        ):
            raise Problem("model_unavailable", status=503, preset=preset.id)
        found.append((task, preset))

    def change(settings: dict) -> None:
        for task, preset in found:
            if task.identity:
                edits.recognise_on(settings, preset, task.cameras)
            else:
                edits.detect_on(settings, preset, task.cameras)

    await server.update(change)
