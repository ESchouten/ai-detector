"""A stand-in for Agrigate's farm service: what happened at a farm's places."""

import json
import socket
from collections.abc import Generator
from contextlib import contextmanager
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Condition, Thread
from urllib.parse import parse_qs, urlsplit

import pytest

_CONNECT = socket.socket.connect


def allow_local_connections(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let a test reach the stand-in, and nothing else, over the network."""

    def connect_local(connection, address):
        assert address[0] == "127.0.0.1", "Only the local farm service is allowed"
        return _CONNECT(connection, address)

    monkeypatch.setattr(socket.socket, "connect", connect_local)


class FarmService:
    """Answers /api/identity/events as the farm service does: at once when
    there is news, and otherwise when some comes or the service closes; and
    /api/cow/animals with its `animals`."""

    def __init__(self, token: str = ""):
        self.token = token
        self.url = ""
        self.asked: list[int] = []
        self.animals: list[dict] = []
        self.herd_asked = 0
        self._events: list[dict] = []
        self._last = 0
        self._news = Condition()
        self._closing = False

    def happen(
        self,
        kind: str,
        number: str,
        at: datetime,
        place: tuple[str, str] = ("10.4.1.101", "Robot 1"),
    ) -> None:
        with self._news:
            self._last += 1
            self._events.append(
                {
                    "seq": self._last,
                    "time": round(at.timestamp() * 1000),
                    "kind": kind,
                    "place": {"id": place[0], "name": place[1], "kind": "milkingRobot"},
                    "animal": {"number": number, "name": "", "responder": ""},
                }
            )
            self._news.notify_all()

    def start_again(self) -> None:
        """Forget everything, as the service does when it is started again."""
        with self._news:
            self._events, self._last = [], 0
            self._news.notify_all()

    def _answer(self, after: int) -> dict:
        with self._news:
            self.asked.append(after)
            self._news.wait_for(
                lambda: self._closing or self._last != after, timeout=30
            )
            return {
                "events": [event for event in self._events if event["seq"] > after],
                "last": self._last,
            }

    @contextmanager
    def serving(self, port: int = 0) -> Generator[None]:
        service = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                url = urlsplit(self.path)
                allowed = (
                    not service.token
                    or self.headers.get("Authorization") == f"Bearer {service.token}"
                )
                paths = ("/api/identity/events", "/api/cow/animals")
                if url.path not in paths or not allowed:
                    self.send_response(401 if not allowed else 404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if url.path == "/api/cow/animals":
                    service.herd_asked += 1
                    answer = {"animals": service.animals}
                else:
                    query = parse_qs(url.query)
                    assert query["wait"] == ["30"]
                    answer = service._answer(int(query["after"][0]))
                body = json.dumps(answer).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
            server.daemon_threads = True
            self.url = f"http://127.0.0.1:{server.server_port}"
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
            thread.start()
            try:
                yield
            finally:
                with self._news:
                    self._closing = True
                    self._news.notify_all()
                server.shutdown()
                thread.join()
