"""All settings at once: as text to edit, a backup, going back to the last
valid ones, and what is set for the whole installation."""

from typing import Annotated, Any, Literal

from fastapi import APIRouter, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, HttpUrl

from aidetector.server.api.common import The
from aidetector.server.downloads import backup_files, settings_in_backup, today, zipped
from aidetector.server.texts import LANGUAGES

router = APIRouter(tags=["settings"])

MAX_BACKUP = 16 * 1024 * 1024


@router.get("/settings")
async def read(server: The) -> dict[str, Any]:
    """The settings as saved; when they cannot be read, why, as a problem."""
    return await server.read()


class Replacement(BaseModel):
    settings: dict[str, Any]
    opened: dict[str, Any]
    """The settings as they were read to edit, to notice a change made since."""


@router.put("/settings", status_code=204)
async def replace(body: Replacement, server: The) -> None:
    await server.settings.replace(body.settings, body.opened)
    await server.read()


class Recovery(BaseModel):
    available: bool
    """Whether there are last valid settings to go back to."""


@router.get("/settings/recovery")
def recovery(server: The) -> Recovery:
    return Recovery(available=server.settings.recovery_available())


@router.post("/settings/recover", status_code=204)
async def recover(server: The) -> None:
    await server.settings.recover()
    await server.read()


@router.get("/settings/backup")
async def backup(server: The) -> StreamingResponse:
    settings = await server.read()
    return StreamingResponse(
        zipped(backup_files(settings)),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="AI-Detector-settings-{today()}.zip"'
        },
    )


@router.post("/settings/restore", status_code=204)
async def restore(file: UploadFile, server: The) -> None:
    """A backup as it was downloaded, of this or of version 1.0."""
    backup = await file.read(MAX_BACKUP + 1)
    await server.settings.restore(settings_in_backup(backup[:MAX_BACKUP]))
    await server.read()
    await server.supervisor.initialize()


class Language(BaseModel):
    language: Literal[LANGUAGES]  # type: ignore[valid-type]


@router.put("/settings/language", status_code=204)
async def language(body: Language, server: The) -> None:
    """Of every device, and of what is sent to Telegram and the phone."""

    def change(settings: dict) -> None:
        settings["language"] = body.language

    await server.update(change)


class Heartbeat(BaseModel):
    """An address that is called while monitoring runs, so that another service notices when it stops."""

    url: HttpUrl
    interval: Annotated[float, Field(ge=5, le=86400)] = 60


@router.get("/settings/heartbeat")
async def heartbeat(server: The) -> Heartbeat | None:
    health = (await server.read()).get("health")
    return (
        Heartbeat(url=health["url"], interval=health.get("interval", 60))
        if health
        else None
    )


@router.put("/settings/heartbeat", status_code=204)
async def save_heartbeat(body: Heartbeat | None, server: The) -> None:
    def change(settings: dict) -> None:
        if body is None:
            settings.pop("health", None)
        else:
            settings["health"] = {
                **(settings.get("health") or {}),
                **body.model_dump(mode="json"),
            }

    await server.update(change)
