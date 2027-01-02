"""Detectors, and what is asked of the cameras."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter
from pydantic import BaseModel, Field

from aidetector.configuration.detectors import WatchedConfig
from aidetector.server.api.snapshot import Changed, Edit, PresetChoice, Task
from aidetector.server.settings.detectors import (
    Chosen,
    cameras_detecting,
    detect_on,
    free_name,
    remove_detector,
    save_detector,
)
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
    app: bool = False
    connection: str | None = None
    classes_off: list[str] | None = None
    """Those of its classes that it does not look for; None leaves that as it
    is, or to the preset of a new one."""
    undo_changes: bool = False
    """What was changed of the settings that its preset gave goes back to those."""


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
        app=body.app,
        connection=body.connection,
        classes_off=body.classes_off,
        undo_changes=body.undo_changes,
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


@router.put("/tasks")
async def save_tasks(body: list[Task], edit: Edit) -> Changed:
    """On which cameras each of these is done. What is not among them stays."""
    server = edit.server
    settings = await server.read()
    wanted = {task.preset for task in body if task.preset}
    presets = {id: server.presets.detectors.get(id) for id in wanted}
    for task in body:
        if (
            task.preset
            and task.cameras
            and not cameras_detecting(settings, task.preset)
        ):
            await server.models.need(detector_models(presets[task.preset]))

    def on_these_cameras(settings: Settings) -> Settings:
        for task in body:
            if task.preset:
                settings = detect_on(
                    settings,
                    task.preset,
                    presets[task.preset],
                    task.cameras,
                    edit.detects(task.preset),
                    app=bool(server.access.phones()),
                )
            elif task.kind:
                settings = recognise_on(settings, task.kind, task.cameras)
        return settings

    return await edit.change(on_these_cameras)
