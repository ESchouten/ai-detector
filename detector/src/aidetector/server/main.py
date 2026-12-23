"""`aidetector --serve`: the server on this computer's network.

It takes the first port it can have: the one it moved to before, 80, then
8070 to 8079, as another program or the rights of an ordinary user may keep it
off a port. Not 8080 to 8099: Agrigate, which often runs on the same computer,
answers there. Version 1.0 moved to 8080 to 8089, and leaves them on updating. Other devices find it as aidetector.local. While it runs,
server.json in the data folder tells the desktop app where it is.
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
from collections.abc import Generator
from pathlib import Path

import uvicorn
from zeroconf import IPVersion, ServiceInfo
from zeroconf.asyncio import AsyncZeroconf

from aidetector.server.api import create_app
from aidetector.server.app import Server
from aidetector.server.cameras.network import lan_addresses
from aidetector.server.logs import server_logging
from aidetector.server.notes import Notes
from aidetector.server.paths import Paths, data_directory

logger = logging.getLogger(__name__)

PORTS = (80, *range(8070, 8080))


def bind(host: str, ports: list[int]) -> socket.socket:
    for index, port in enumerate(ports):
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if sys.platform != "win32":
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            server.bind((host, port))
        except OSError as error:
            server.close()
            taken = error.errno in (errno.EADDRINUSE, errno.EACCES, 10013, 10048)
            if taken and index < len(ports) - 1:
                continue
            raise
        server.listen(128)
        return server
    raise OSError(errno.EADDRINUSE, "no port")


@contextlib.asynccontextmanager
async def advertised(port: int):
    """Found on the network as aidetector.local; without multicast, only by address."""
    zeroconf = None
    try:
        zeroconf = AsyncZeroconf(ip_version=IPVersion.V4Only)
        info = ServiceInfo(
            "_http._tcp.local.",
            "AI Detector._http._tcp.local.",
            port=port,
            server="aidetector.local.",
            parsed_addresses=lan_addresses(),
        )
        await zeroconf.async_register_service(info, allow_name_change=True)
    except (OSError, ValueError) as error:
        logger.warning("Not found on the network by name: %s", error)
    try:
        yield
    finally:
        if zeroconf:
            with contextlib.suppress(OSError):
                await zeroconf.async_close()


@contextlib.contextmanager
def noted(directory: Path, port: int) -> Generator[None]:
    file = directory / "server.json"
    file.write_text(json.dumps({"port": port, "pid": os.getpid()}), "utf-8")
    try:
        yield
    finally:
        file.unlink(missing_ok=True)


def stop_when_told(server: uvicorn.Server) -> None:
    """For the program that started this one: it stops when that says `quit` on
    standard input, or goes away."""
    loop = asyncio.get_running_loop()

    def listen() -> None:
        for line in sys.stdin:
            if line.strip() == "quit":
                break
        loop.call_soon_threadsafe(setattr, server, "should_exit", True)

    threading.Thread(target=listen, name="stdin", daemon=True).start()


def serve(
    data: Path | None,
    host: str = "0.0.0.0",
    port: int | None = None,
    attached: bool = False,
) -> int:
    packaged = bool(getattr(sys, "frozen", False))
    paths = Paths(data or data_directory(packaged))
    paths.data.mkdir(parents=True, exist_ok=True)
    server_logging(paths.logs)
    notes = Notes(paths.notes)
    kept = notes.port if notes.port in PORTS else None
    ports = [port] if port else list(dict.fromkeys([kept or 80, *PORTS]))
    try:
        listening = bind(host, ports)
    except OSError as error:
        logger.error("Cannot listen on port %s: %s", ports[-1], error)
        print(
            f"AI Detector cannot open port {ports[-1]}: {error.strerror}",
            file=sys.stderr,
        )
        return 3
    chosen = listening.getsockname()[1]
    if not port and chosen != (notes.port or 80):
        notes.set_port(chosen)
    app = create_app(Server(paths))
    config = uvicorn.Config(
        app, log_config=None, access_log=False, ws="websockets-sansio", lifespan="on"
    )
    suffix = "" if chosen == 80 else f":{chosen}"

    async def run() -> None:
        async with advertised(chosen):
            with noted(paths.data, chosen):
                print(f"AI Detector is ready at http://127.0.0.1:{chosen}/", flush=True)
                for address in lan_addresses():
                    print(f"On the network: http://{address}{suffix}", flush=True)
                access = app.state.server.access
                if not access.devices():
                    code, _ = access.create_pairing()
                    print(
                        f"Pairing code for another device, for five minutes: {code}",
                        flush=True,
                    )
                running = uvicorn.Server(config)
                if attached:
                    stop_when_told(running)
                await running.serve(sockets=[listening])

    asyncio.run(run())
    return 0
