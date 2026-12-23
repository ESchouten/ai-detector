"""The server put together: what it holds, what runs beside the requests, and
the rules of who may ask what.

The API is under /api/v1 and speaks in codes: a `Problem` answers as
`{"code": ..., "params": {...}}`, a status as states and reasons, and the app
puts them into words. The app itself, built for the browser, is served at /.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from aidetector.contract.messages import Words
from aidetector.server import providers
from aidetector.server.about import PREVIEW, VERSION
from aidetector.server.access import Access
from aidetector.server.alarm import OutageWatch, publish
from aidetector.server.api import ROUTERS
from aidetector.server.api.common import device_of, requested_language
from aidetector.server.cameras.checks import CameraChecks
from aidetector.server.cameras.onvif import Search
from aidetector.server.cameras.relocation import Move, Relocation
from aidetector.server.history import WatchHistory, watch_state
from aidetector.server.individuals import Individuals
from aidetector.server.live import LiveHub
from aidetector.server.notes import Notes
from aidetector.server.nvidia import NvidiaRuntime
from aidetector.server.paths import Paths
from aidetector.server.problems import Problem
from aidetector.server.recordings import Archive
from aidetector.server.settings import edits
from aidetector.server.settings.form import Json
from aidetector.server.settings.presets import Presets, follow_presets, newer_presets
from aidetector.server.settings.store import SettingsFiles, SettingsStore
from aidetector.server.supervisor import Supervisor
from aidetector.server.telegram import Telegram, TelegramApi
from aidetector.server.texts import has_text, text

logger = logging.getLogger(__name__)

API = "/api/v1"
OPEN = {f"{API}/access", f"{API}/pair"}
"""What a device that is not paired yet may ask."""
PRESETS_EVERY = 24 * 60 * 60.0


def app_directory() -> Path | None:
    """The app built for the browser: beside the program, or in the checkout."""
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[4]))
    for candidate in (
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


@dataclass
class Server:
    """Everything one installation has, made once."""

    paths: Paths
    client: httpx.AsyncClient = field(
        default_factory=lambda: httpx.AsyncClient(follow_redirects=True, timeout=30)
    )

    def __post_init__(self) -> None:
        paths = self.paths
        self.notes = Notes(paths.notes)
        self.access = Access(self.notes)
        self.supervisor = Supervisor(paths.data, self.notes)
        self.settings = SettingsStore(
            SettingsFiles(paths.config, self.notes), self.supervisor
        )
        self.presets = Presets(own=paths.presets, preview=PREVIEW)
        self.archive = Archive(paths.detections)
        self.individuals = Individuals(paths.individuals)
        self.history = WatchHistory(paths.history)
        self.checks = CameraChecks(paths.camera_checks)
        self.search = Search(self.client)
        self.live = LiveHub(self._sources)
        self.telegram = Telegram(
            TelegramApi(self.client),
            self.archive,
            lambda: list(self.known().get("recipients", {}).values()),
            lambda: self.known().get("language"),
        )
        self._known: Json = {}
        hooks = self.supervisor.hooks
        hooks.message = self.live.take
        hooks.started = [lambda _, tell: self.live.begin(tell), self._follow]
        hooks.ended = [self.live.end]
        hooks.words = words
        hooks.prepare = NvidiaRuntime(
            Path(sys.executable).parent / "nvidia-runtime",
            paths.data,
            self.supervisor.transcript.note,
        ).prepare

    # ---- the settings as last read ---------------------------------------------------------

    def known(self) -> Json:
        """The settings as last read: what runs beside the requests goes on
        with those while the file cannot be read."""
        return self._known

    async def read(self) -> Json:
        self._known = await self.settings.read()
        return self._known

    async def update[T](self, change, restart: bool = False) -> T:
        result = await self.settings.update(change, restart)
        await self.read()
        return result

    def _sources(self) -> dict[str, str]:
        return {
            id: camera["source"]
            for id, camera in self.known().get("cameras", {}).items()
        }

    # ---- beside the requests ---------------------------------------------------------------

    async def _follow(self, settings: Json, tell) -> None:
        await providers.follow(self.client, settings, tell)

    async def _sample(self) -> None:
        """Every ten seconds: the cameras' states for their history."""
        while True:
            states = {
                camera.id: watch_state(camera.state)
                for camera in self.supervisor.status().cameras
            }
            try:
                await asyncio.to_thread(
                    self.history.sample, states if self.supervisor.monitoring else {}
                )
            except OSError:
                logger.exception("Could not note when the cameras were watched")
            await asyncio.sleep(10)

    async def _follow_presets(self) -> None:
        """Detectors that follow a published preset take its newer version, daily."""
        while True:
            try:
                presets = await self.presets.followed(self.client)
                if self.known() and newer_presets(self.known(), presets):
                    changed = await self.update(
                        lambda settings: follow_presets(settings, presets)
                    )
                    if changed:
                        logger.info(
                            "Detectors follow newer presets: %s", ", ".join(changed)
                        )
            except (httpx.HTTPError, ValueError, Problem) as error:
                logger.warning("Could not look for newer presets: %s", error)
            await asyncio.sleep(PRESETS_EVERY)

    def _watched(self) -> set[str] | None:
        if not self.supervisor.monitoring:
            return None
        return {
            c.id for c in self.supervisor.status().cameras if c.state == "monitoring"
        }

    async def _moved(self, moves: list[Move]) -> None:
        settings = self.known()
        topic = OutageWatch.topic(settings)
        language = settings.get("language")
        cameras = settings.get("cameras", {})
        lines = [
            "📍 "
            + text(
                language,
                "relocation.moved",
                camera=cameras[m.id].get("name", m.id),
                host=m.host,
            )
            for m in moves
            if m.id in cameras
        ]
        if topic and lines:
            with contextlib.suppress(Problem):
                await publish(
                    self.client,
                    topic,
                    "\n".join([*lines, text(language, "relocation.tip")]),
                    "default",
                )

    async def _relocate(self, moves: list[Move]) -> list[Move]:
        made = await self.update(
            lambda settings: edits.relocate_cameras(
                settings, [(m.id, m.source, m.host) for m in moves]
            ),
            restart=True,
        )
        return [Move(*move) for move in made]

    async def _remember(self, id: str, source: str, device: dict[str, str]) -> None:
        await self.update(
            lambda settings: edits.remember_device(settings, id, source, device)
        )

    @asynccontextmanager
    async def running(self) -> AsyncIterator[None]:
        """While the server serves: the detector and what goes on beside it."""
        last_running = await asyncio.to_thread(self.history.start)
        with contextlib.suppress(Problem):
            await self.read()
        outages = OutageWatch(
            self.client,
            self.known,
            self._watched,
            self.notes.set_outages,
            self.notes.outages,
            last_running if self.notes.monitoring else None,
        )
        relocation = Relocation(
            self.known,
            lambda: (
                None
                if not self.supervisor.monitoring
                else {c.id: c.state for c in self.supervisor.status().cameras}
            ),
            self._remember,
            self._relocate,
            self._moved,
            time.time,
        )
        work = [
            self._sample(),
            self._follow_presets(),
            self.telegram.run(),
            outages.run(),
            relocation.run(),
        ]
        tasks = [asyncio.create_task(job) for job in work]
        await self.supervisor.initialize()
        try:
            yield
        finally:
            for task in tasks:
                task.cancel()
            await self.supervisor.stop(disable=False)
            self.live.close()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.client.aclose()


def words(settings: Json) -> Words:
    """What the detector's messages to people say, in the settings' language."""
    language = settings.get("language")
    return Words(
        question=text(language, "question"),
        individuals={
            kind: text(language, f"kind.{kind}.called", name="{name}")
            for kind in settings.get("individuals", {})
            if has_text(f"kind.{kind}.called")
        },
    )


# ---- who may ask -----------------------------------------------------------------------------


def create_app(server: Server) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        async with server.running():
            yield

    app = FastAPI(
        title="AI Detector",
        version=VERSION,
        lifespan=lifespan,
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
