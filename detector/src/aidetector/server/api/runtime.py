"""Monitoring: its state, and switching it on and off."""

import asyncio

from fastapi import APIRouter

from aidetector.server.api.common import The
from aidetector.server.status import RuntimeStatus

router = APIRouter(tags=["runtime"])


@router.get("/runtime")
def status(server: The) -> RuntimeStatus:
    return server.supervisor.status()


@router.post("/runtime/start")
async def start(server: The) -> RuntimeStatus:
    """Answers at once: getting ready can take half an hour the first time."""
    await server.read()
    asyncio.create_task(server.supervisor.start())
    await asyncio.sleep(0)
    return server.supervisor.status()


@router.post("/runtime/stop")
async def stop(server: The) -> RuntimeStatus:
    asyncio.create_task(server.supervisor.stop())
    await asyncio.sleep(0)
    return server.supervisor.status()
