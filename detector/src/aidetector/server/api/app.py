"""The API and the app for the browser, served together."""

from __future__ import annotations

import os
import sys
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic.json_schema import models_json_schema

from aidetector.server import phones
from aidetector.server.api import (
    access,
    alerts,
    attention,
    cameras,
    connections,
    detectors,
    individuals,
    live,
    monitoring,
    recognition,
    recordings,
    settings,
    snapshot,
    storage,
)
from aidetector.server.api.common import known
from aidetector.server.installation import Installation
from aidetector.server.problems import Problem

BUILT = "app/composeApp/build/dist/wasmJs/productionExecutable"
PARTS = (
    access,
    snapshot,
    cameras,
    detectors,
    alerts,
    connections,
    recognition,
    individuals,
    recordings,
    attention,
    monitoring,
    storage,
    settings,
)


def _api() -> APIRouter:
    router = APIRouter(prefix="/api/v1")
    router.include_router(access.open_router)
    for part in PARTS:
        router.include_router(part.router, dependencies=[Depends(known)])
    router.include_router(live.router)
    return router


def _browser_app() -> Path | None:
    """The app as built for browsers: `AIDETECTOR_APP`, the one that comes with
    the program, or that of a checkout."""
    if chosen := os.environ.get("AIDETECTOR_APP"):
        return Path(chosen)
    packaged = getattr(sys, "_MEIPASS", None)
    built = (
        Path(packaged) / "app-web"
        if packaged
        else Path(__file__).resolve().parents[5] / BUILT
    )
    return built if built.is_dir() else None


async def _problem(_: Request, problem: Exception) -> JSONResponse:
    assert isinstance(problem, Problem)
    told = {"code": problem.code, "params": problem.params}
    return JSONResponse(told, status_code=problem.status)


class _Revalidated(StaticFiles):
    """The browser asks each time whether a file changed, which after an
    update it did, and else gets no more than that it did not."""

    def file_response(self, *args: Any, **kwargs: Any) -> Any:
        response = super().file_response(*args, **kwargs)
        response.headers.setdefault("Cache-Control", "no-cache")
        return response


def create_app(installation: Installation) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
        async with installation.running():
            yield

    app = FastAPI(lifespan=lifespan, openapi_url=None)
    app.state.installation = installation
    app.add_exception_handler(Problem, _problem)
    # The app for the browser is 16 MB, of which a third is left. Pictures, clips
    # and ZIP files are small as they are, and pass as they are.
    app.add_middleware(GZipMiddleware, compresslevel=6)
    app.include_router(_api())
    if built := _browser_app():
        app.mount("/", _Revalidated(directory=built, html=True))
    return app


def openapi() -> dict[str, Any]:
    """config/api.schema.json, by which the app's types are checked."""
    app = FastAPI(title="AI Detector", version="1")
    app.include_router(_api())
    described = app.openapi()
    # Of the live connection and of what phones are sent, OpenAPI can only tell
    # what the messages are.
    _, messages = models_json_schema(
        [(message, "serialization") for message in (*live.MESSAGES, *phones.MESSAGES)],
        ref_template="#/components/schemas/{model}",
    )
    described["components"]["schemas"].update(messages["$defs"])
    return described
