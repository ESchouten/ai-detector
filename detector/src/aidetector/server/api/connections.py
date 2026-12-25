"""The AI services that are asked whether a detection is right."""

from __future__ import annotations

import asyncio
import json
import tempfile
from typing import cast

from fastapi import APIRouter

from aidetector.configuration.services import AiConnectionConfig
from aidetector.server.api.common import Server
from aidetector.server.api.snapshot import Changed, Edit
from aidetector.server.problems import Code, Problem
from aidetector.server.settings.alerts import remove_connection, save_connection
from aidetector.server.settings.model import written

router = APIRouter(prefix="/connections")

ANSWERS_WITHIN = 45.0


@router.post("")
async def add(body: AiConnectionConfig, edit: Edit) -> Changed:
    return await edit.save(lambda s: save_connection(s, None, body))


@router.put("/{id}")
async def change(id: str, body: AiConnectionConfig, edit: Edit) -> Changed:
    return await edit.save(lambda s: save_connection(s, id, body))


@router.delete("/{id}")
async def remove(id: str, edit: Edit) -> Changed:
    return await edit.change(lambda s: remove_connection(s, id))


@router.post("/test", status_code=204)
async def test(body: AiConnectionConfig, server: Server) -> None:
    """Has the detector ask it about a picture that it makes itself."""
    with tempfile.NamedTemporaryFile(
        "w", suffix=".json", encoding="utf-8", delete_on_close=False
    ) as file:
        json.dump(written(body), file)
        file.close()
        process = await server.supervisor.command.start(
            "--test-vlm",
            file.name,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            said, _ = await asyncio.wait_for(process.communicate(), ANSWERS_WITHIN)
        except TimeoutError:
            process.kill()
            await process.wait()
            raise Problem("ai_late", status=503) from None
    *_, outcome = ["invalid", *said.decode("utf-8", "replace").split()]
    if outcome != "passed":
        raise Problem(cast("Code", f"ai_{outcome}"), status=503)
