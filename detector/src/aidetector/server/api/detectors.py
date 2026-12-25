"""Detectors, and what is asked of the cameras."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter
from pydantic import BaseModel, Field

from aidetector.configuration.detectors import WatchedConfig
from aidetector.server.api.snapshot import Changed, Edit, PresetChoice
from aidetector.server.settings.detectors import (
    Chosen,
    cameras_detecting,
    detect_on,
    free_name,
    remove_detector,
    save_detector,
)
from aidetector.server.settings.following import brought_detector
from aidetector.server.settings.model import Settings
from aidetector.server.settings.presets import detector_models
from aidetector.server.settings.recognition import recognise_on

router = APIRouter()


class DetectorChange(BaseModel):
    name: Annotated[str, Field(max_length=80)] = ""
    """Empty to name it after what its preset detects."""
    preset: PresetChoice | None = None
    """None for one that has settings of its own, which stay as they are."""
    cameras: dict[str, WatchedConfig]
    recipients: list[str] = []
    alarm: bool = False
    connection: str | None = None


async def _save(edit: Edit, id: str | None, body: DetectorChange) -> Changed:
    server = edit.server
    choice = body.preset.chosen() if body.preset else None
    present = (await server.read()).detectors.get(id or "")
    if choice and (not present or PresetChoice.of(present.preset) != body.preset):
        preset = server.presets.detectors.get(choice.id, choice.mode)
        await server.models.need(detector_models(preset))
    name = body.name.strip()
    if choice and not name:
        name = free_name(server.settings, edit.detects(choice.id))
    chosen = Chosen(
        name=name,
        preset=choice,
        cameras=body.cameras,
        recipients=body.recipients,
        alarm=body.alarm,
        connection=body.connection,
    )
    presets = server.presets.detectors.valid()
    return await edit.save(lambda s: save_detector(s, id, chosen, presets))


@router.post("/detectors")
async def add(body: DetectorChange, edit: Edit) -> Changed:
    return await _save(edit, None, body)


@router.put("/detectors/{id}")
async def change(id: str, body: DetectorChange, edit: Edit) -> Changed:
    return await _save(edit, id, body)


@router.delete("/detectors/{id}")
async def remove(id: str, edit: Edit) -> Changed:
    return await edit.change(lambda s: remove_detector(s, id))


# ---- what is asked of the cameras -------------------------------------------------------


class TaskChoice(BaseModel):
    preset: str
    recognises: bool = False
    cameras: list[str]


@router.put("/tasks")
async def save_tasks(body: list[TaskChoice], edit: Edit) -> Changed:
    """On which cameras each of these is done. What is not among them stays."""
    server = edit.server
    settings = await server.read()
    changes = []
    for task in body:
        if task.recognises:
            identity = server.presets.identities.get(task.preset)
            models = identity.models
            already = brought_detector(settings, identity.kind) is not None

            def change(s: Settings, task=task, identity=identity) -> Settings:
                return recognise_on(s, task.preset, identity, task.cameras)

        else:
            preset = server.presets.detectors.get(task.preset)
            models = detector_models(preset)
            already = bool(cameras_detecting(settings, task.preset))

            name = edit.detects(task.preset)

            def change(s: Settings, task=task, preset=preset, name=name) -> Settings:
                return detect_on(s, task.preset, preset, task.cameras, name)

        if task.cameras and not already:
            await server.models.need(models)
        changes.append(change)

    def all_of_them(settings: Settings) -> Settings:
        for change in changes:
            settings = change(settings)
        return settings

    return await edit.change(all_of_them)
