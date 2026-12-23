"""AI connections, which a detector asks to check what it saw."""

import asyncio
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from aidetector.server.api.common import The
from aidetector.server.problems import Problem
from aidetector.server.settings import edits

router = APIRouter(tags=["connections"])


@router.get("/connections")
async def connections(server: The) -> list[dict[str, Any]]:
    return [
        {"id": id, **c} for id, c in (await server.read())["ai_connections"].items()
    ]


class Saved(BaseModel):
    id: str


@router.post("/connections")
async def add(connection: dict[str, Any], server: The) -> Saved:
    return Saved(
        id=await server.update(lambda s: edits.save_connection(s, None, connection))
    )


@router.put("/connections/{id}")
async def change(id: str, connection: dict[str, Any], server: The) -> Saved:
    return Saved(
        id=await server.update(lambda s: edits.save_connection(s, id, connection))
    )


@router.delete("/connections/{id}", status_code=204)
async def delete(id: str, server: The) -> None:
    await server.update(lambda s: edits.delete_connection(s, id))


@router.post("/connections/test", status_code=204)
async def test(connection: dict[str, Any], server: The) -> None:
    """Asks the model about a made-up picture, to see that it answers."""
    checked = edits.checked_connection(connection)
    command = server.supervisor.command
    descriptor, name = tempfile.mkstemp(suffix=".json", dir=server.paths.data)
    file = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(checked, output)
        process = await asyncio.create_subprocess_exec(
            command.program,
            *command.arguments,
            "--test-vlm",
            str(file),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env={**os.environ, **(command.environment or {})},
        )
        try:
            output, _ = await asyncio.wait_for(process.communicate(), 45)
        except TimeoutError:
            process.kill()
            await process.wait()
            raise Problem("ai_late", status=503) from None
    finally:
        file.unlink(missing_ok=True)
    said = output.decode(errors="replace").strip().splitlines()
    result = said[-1] if said else "invalid"
    if process.returncode != 0 or result != "passed":
        raise Problem(f"ai_{result}", status=503 if process.returncode == 1 else 400)
