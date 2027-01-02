"""Watching: how it goes, switching it on and off, and what the detector says."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import PlainTextResponse, StreamingResponse

from aidetector.server.api.access import VERSION
from aidetector.server.api.common import Server, saved_as
from aidetector.server.downloads.diagnostics import diagnostics
from aidetector.server.monitoring.status import Status

router = APIRouter()


@router.get("/monitoring")
def status(server: Server) -> Status:
    return server.status()


@router.post("/monitoring/start")
async def start(server: Server) -> Status:
    """Answers at once. Getting ready can take half an hour the first time."""
    server.supervisor.start()
    return server.status()


@router.post("/monitoring/stop")
async def stop(server: Server) -> Status:
    server.supervisor.stop()
    return server.status()


@router.get("/log", response_class=PlainTextResponse)
def log(server: Server) -> str:
    """How the detector last started, and what it said since."""
    return server.supervisor.transcript.read()


@router.get("/diagnostics")
def save_diagnostics(server: Server) -> StreamingResponse:
    runtime = server.status().model_dump(mode="json")
    return saved_as("diagnostics", diagnostics(server.paths, VERSION, runtime))
