"""The server's API, for the app: under /api/v1, one module for each part of
the app, and the app built for the browser at /.

The API speaks in codes: a `Problem` answers as `{"code": ..., "params": {...}}`,
a status as states and reasons, and the app puts them into words. A device
that is not paired may only ask for access and pair.
"""

from __future__ import annotations

import os
import sys
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from aidetector.server.about import VERSION
from aidetector.server.api import (
    access,
    alerts,
    cameras,
    connections,
    detectors,
    identities,
    live,
    logs,
    recordings,
    runtime,
    settings,
    storage,
)
from aidetector.server.api.common import device_of, requested_language
from aidetector.server.app import Server
from aidetector.server.problems import Problem

API = "/api/v1"
OPEN = {f"{API}/access", f"{API}/pair"}
"""What a device that is not paired yet may ask."""

ROUTERS = [
    module.router
    for module in (
        access,
        runtime,
        settings,
        cameras,
        detectors,
        alerts,
        connections,
        recordings,
        identities,
        storage,
        logs,
        live,
    )
]


def app_directory() -> Path | None:
    """The app built for the browser: `AIDETECTOR_APP`, beside the program, or in
    the checkout."""
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[5]))
    chosen = os.environ.get("AIDETECTOR_APP")
    for candidate in (
        *([Path(chosen)] if chosen else []),
        root / "app-web",
        root
        / "app"
        / "composeApp"
        / "build"
        / "dist"
        / "wasmJs"
        / "productionExecutable",
    ):
        if (candidate / "index.html").is_file():
            return candidate
    return None


def create_app(server: Server) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
        async with server.running():
            yield

    app = FastAPI(
        title="AI Detector",
        version=VERSION,
        lifespan=lifespan,
        openapi_url=None,
        docs_url=None,
        redoc_url=None,
    )
    app.state.server = server

    @app.exception_handler(Problem)
    async def problem(_: Request, error: Problem) -> JSONResponse:
        return JSONResponse(
            {"code": error.code, "params": error.params}, status_code=error.status
        )

    @app.middleware("http")
    async def guard(request: Request, call_next) -> Response:
        path = request.url.path
        if path.startswith("/api/"):
            device = device_of(request)
            if device is None and path not in OPEN:
                return JSONResponse(
                    {"code": "pair_first", "params": {}}, status_code=401
                )
            request.state.device = device
            language = requested_language(request)
            server.settings.requested_language = lambda: language
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        if path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    for router in ROUTERS:
        app.include_router(router, prefix=API)

    if built := app_directory():

        @app.get("/", include_in_schema=False)
        async def page() -> FileResponse:
            return FileResponse(
                built / "index.html", headers={"Cache-Control": "no-cache"}
            )

        app.mount("/", StaticFiles(directory=built), name="app")
    return app


def openapi() -> dict:
    """What the API is, for the types of the app (config/api.schema.json)."""
    app = FastAPI(title="AI Detector", version="1")
    for router in ROUTERS:
        app.include_router(router, prefix=API)
    return app.openapi()
