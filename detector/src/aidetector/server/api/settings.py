"""What is set for the whole installation, all settings as text, and a backup."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import AnyHttpUrl, BaseModel, Field

from aidetector.configuration.services import HealthcheckConfig
from aidetector.server.api.common import Server, saved_as
from aidetector.server.api.snapshot import Changed, Edit
from aidetector.server.downloads.backup import backup, in_backup
from aidetector.server.settings.model import Settings, changed, written

router = APIRouter()

Language = Literal[
    "en", "nl", "de", "fr", "es", "it", "pt", "pl", "ru", "uk", "tr", "zh"
]


class LanguageChange(BaseModel):
    language: Language


@router.put("/language")
async def choose_language(body: LanguageChange, edit: Edit) -> Changed:
    """Of the app on every device, and of what is sent to people."""
    return await edit.change(lambda s: s.having(language=body.language))


class HeartbeatChange(BaseModel):
    url: AnyHttpUrl
    interval: Annotated[float, Field(ge=5, le=24 * 60 * 60)] = 60


@router.put("/heartbeat")
async def change_heartbeat(body: HeartbeatChange, edit: Edit) -> Changed:
    def change(settings: Settings) -> Settings:
        present = settings.health or HealthcheckConfig(url=str(body.url))
        health = changed(present, url=str(body.url), interval=body.interval)
        return settings.having(health=health)

    return await edit.change(change)


@router.delete("/heartbeat")
async def stop_heartbeat(edit: Edit) -> Changed:
    return await edit.change(lambda s: s.having(health=None))


# ---- as text ----------------------------------------------------------------------------


@router.get("/settings")
async def all_settings(server: Server) -> dict[str, Any]:
    return written(await server.read())


class Edited(BaseModel):
    settings: dict[str, Any]
    opened: dict[str, Any]
    """As they were when a person began to edit them."""


@router.put("/settings")
async def replace(body: Edited, edit: Edit) -> Changed:
    await edit.server.take(edit.server.store.replace(body.settings, body.opened))
    return edit.now()


# ---- a backup, and what to do when the settings cannot be read --------------------------


@router.get("/settings/backup")
async def save_backup(server: Server) -> StreamingResponse:
    return saved_as("settings", backup(await server.read()))


@router.post("/settings/restore")
async def restore(file: UploadFile, edit: Edit) -> Changed:
    config, app = in_backup(await file.read())
    await edit.server.take(edit.server.store.restore(config, app))
    return edit.now()


class Recovery(BaseModel):
    possible: bool
    """There are last valid settings to go back to."""


@router.get("/settings/recovery")
def recovery(server: Server) -> Recovery:
    return Recovery(possible=server.store.recoverable())


@router.post("/settings/recover")
async def recover(edit: Edit) -> Changed:
    await edit.server.take(edit.server.store.recover())
    return edit.now()
