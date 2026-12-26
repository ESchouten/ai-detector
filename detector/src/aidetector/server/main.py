"""`aidetector --serve`: the server on this computer and its network.

It listens at port 80, where people need not type one, or at the first of 8070
to 8079 that is free, as when another program or the rights of an ordinary
user keep it off that. It stays where it was before. Ports from 8080 on are
left alone: Agrigate, often on the same computer, is at 8099 or 8080.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import json
import logging
import os
import socket
import sys
import threading
from collections.abc import AsyncGenerator, Generator, Iterable
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

import uvicorn
from zeroconf import IPVersion, ServiceInfo
from zeroconf.asyncio import AsyncZeroconf

from aidetector.server.api.app import create_app
from aidetector.server.cameras.network import reachable_addresses
from aidetector.server.installation import Installation
from aidetector.server.logs import log_to
from aidetector.server.paths import Paths, data_directory

logger = logging.getLogger(__name__)

PORTS = (80, *range(8070, 8080))
CANNOT_LISTEN = 3
"""The exit code by which the desktop app knows that no port was free."""
TAKEN = {errno.EADDRINUSE, errno.EACCES, 10013, 10048}
"""Of a port that another program has or this user may not have; the last two
are those of Windows."""


def listen(host: str, ports: Iterable[int]) -> socket.socket:
    """On the first of these ports that can be had."""
    refused = OSError(errno.EADDRINUSE, "No port is free")
    for port in ports:
        listening = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if sys.platform != "win32":
            listening.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listening.bind((host, port))
            # Who comes before the server is up has to wait, and is not refused.
            listening.listen()
            return listening
        except OSError as error:
            listening.close()
            if error.errno not in TAKEN:
                raise
            refused = error
    raise refused


@asynccontextmanager
async def found_by_name(port: int) -> AsyncGenerator[None]:
    """Answers for aidetector.local, where the network lets it."""
    service = ServiceInfo(
        "_http._tcp.local.",
        "AI Detector._http._tcp.local.",
        port=port,
        server="aidetector.local.",
        parsed_addresses=reachable_addresses(),
    )
    try:
        network = AsyncZeroconf(ip_version=IPVersion.V4Only)
    except OSError as error:
        logger.warning("Not to be found as aidetector.local: %s", error)
        yield
        return
    try:
        await network.async_register_service(service, allow_name_change=True)
        yield
    finally:
        await network.async_close()


@contextmanager
def noted(data: Path, port: int) -> Generator[None]:
    """server.json tells the desktop app where the server of this folder is,
    unless the disk is full."""
    file = data / "server.json"
    try:
        file.write_text(json.dumps({"port": port, "pid": os.getpid()}), "utf-8")
    except OSError as error:
        logger.warning("Could not note where this server is: %s", error)
    try:
        yield
    finally:
        file.unlink(missing_ok=True)


def stop_with_starter(server: uvicorn.Server) -> None:
    """Stops when the program that started this one says `quit` on standard
    input, or is gone."""
    loop = asyncio.get_running_loop()

    def wait() -> None:
        for line in sys.stdin:
            if line.strip() == "quit":
                break
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(setattr, server, "should_exit", True)

    threading.Thread(target=wait, daemon=True).start()


def _greet(installation: Installation, port: int, attached: bool) -> None:
    """Where the app is, also for a computer without a screen."""
    at = "" if port == 80 else f":{port}"
    print(f"AI Detector is ready at http://127.0.0.1{at}", flush=True)
    if attached:
        return
    for address in reachable_addresses():
        print(f"On the network: http://{address}{at}", flush=True)
    if not installation.access.devices():
        code = installation.access.begin_pairing().code
        print(f"Pairing code, for five minutes: {code}", flush=True)


async def _run(
    installation: Installation, port: int, attached: bool, listening: socket.socket
) -> None:
    config = uvicorn.Config(
        create_app(installation),
        log_config=None,
        access_log=False,
        ws="websockets-sansio",
        # What goes over it is pictures, which do not get any smaller.
        ws_per_message_deflate=False,
        lifespan="on",
    )
    server = uvicorn.Server(config)
    async with found_by_name(port):
        with noted(installation.paths.data, port):
            _greet(installation, port, attached)
            if attached:
                stop_with_starter(server)
            await server.serve(sockets=[listening])


def serve(
    data: Path | None = None,
    host: str = "0.0.0.0",
    port: int | None = None,
    attached: bool = False,
) -> int:
    paths = Paths(data or data_directory(packaged=bool(getattr(sys, "frozen", False))))
    paths.data.mkdir(parents=True, exist_ok=True)
    log_to(paths.logs)
    installation = Installation(paths)
    before = installation.notes.read().port
    kept = [before] if before in PORTS else []
    try:
        listening = listen(host, [port] if port else [*kept, *PORTS])
    except OSError as error:
        logger.error("No port to listen on: %s", error)
        return CANNOT_LISTEN
    at = listening.getsockname()[1]
    if not port:
        installation.notes.note(port=at if at != PORTS[0] else None)
    asyncio.run(_run(installation, at, attached, listening))
    return 0
