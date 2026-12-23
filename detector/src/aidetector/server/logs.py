"""What the server and the detector say, kept for diagnostics without secrets."""

from __future__ import annotations

import logging
import re
import threading
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

_PARAMETER = re.compile(
    r"((?:^|[?&;/])(?:user(?:name)?|pass(?:word)?|pwd|token|key|api_key)=)([^&;\s]+)",
    re.IGNORECASE,
)
_URL = re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s\r\n]+", re.IGNORECASE)
_BOT = re.compile(r"\bbot\d+:[A-Za-z0-9_-]+")
_CODE = re.compile(r"(pairing code:\s*)\d{6}", re.IGNORECASE)
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def _source(text: str) -> str:
    text = _PARAMETER.sub(r"\1***", text)
    try:
        parts = urlsplit(text)
    except ValueError:
        return text
    if "@" not in parts.netloc:
        return text
    login, _, host = parts.netloc.rpartition("@")
    user, colon, password = login.partition(":")
    hidden = ("***" if user else "") + (":***" if colon and password else "")
    return urlunsplit(parts._replace(netloc=f"{hidden}@{host}"))


def redact(text: str) -> str:
    """Without logins, keys, bot tokens and pairing codes."""
    text = _PARAMETER.sub(r"\1***", text)
    text = _CODE.sub(r"\1***", text)
    text = _BOT.sub("bot***", text)
    return _URL.sub(lambda match: _source(match.group(0)), text)


class RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


def server_logging(directory: Path, level: int = logging.INFO) -> None:
    """The server's own log: the console and `logs/server.log`."""
    directory.mkdir(parents=True, exist_ok=True)
    formatter = RedactingFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    handlers: list[logging.Handler] = [
        logging.StreamHandler(),
        RotatingFileHandler(
            directory / "server.log",
            maxBytes=2_000_000,
            backupCount=2,
            encoding="utf-8",
        ),
    ]
    root = logging.getLogger()
    root.setLevel(level)
    # The ONVIF library sets up logging of its own as it is imported.
    for handler in list(root.handlers):
        root.removeHandler(handler)
    for handler in handlers:
        handler.setFormatter(formatter)
        root.addHandler(handler)


START_LIMIT = 32 * 1024
RECENT_LIMIT = 96 * 1024
OMITTED = "\n\n[Earlier activity omitted; startup and latest output are retained.]\n\n"


class Transcript:
    """What the detector of the current monitoring attempt said: its start and
    its latest part, written at most once a second."""

    def __init__(self, path: Path):
        self.path = path
        self._start = ""
        self._recent = ""
        self._truncated = False
        self._lock = threading.Lock()
        self._timer: threading.Timer | None = None

    def begin(self, resumed: bool = False) -> None:
        with self._lock:
            if not resumed:
                self._start, self._recent, self._truncated = "", "", False
            elif not self._start:
                self._start = self._tail()[-START_LIMIT:]
        self.note(
            "Resuming monitoring after the server started"
            if resumed
            else "Starting monitoring"
        )

    def note(self, line: str) -> None:
        """A line of the server's own, with the time."""
        self.append(f"{datetime.now(UTC).isoformat(timespec='milliseconds')} {line}\n")

    def append(self, text: str) -> None:
        clean = redact(_ANSI.sub("", text))
        with self._lock:
            room = max(0, START_LIMIT - len(self._start))
            self._start += clean[:room]
            self._recent += clean[room:]
            if len(self._recent) > RECENT_LIMIT:
                self._recent = self._recent[-RECENT_LIMIT:]
                self._recent = self._recent[self._recent.find("\n") + 1 :]
                self._truncated = True
            if self._timer is None:
                self._timer = threading.Timer(1.0, self.flush)
                self._timer.daemon = True
                self._timer.start()

    def read(self) -> str:
        with self._lock:
            return self._snapshot() if self._start else self._tail()

    def _snapshot(self) -> str:
        return self._start + (OMITTED if self._truncated else "") + self._recent

    def _tail(self) -> str:
        try:
            with self.path.open("rb") as file:
                file.seek(0, 2)
                size = file.tell()
                file.seek(max(0, size - 512 * 1024))
                return redact(file.read().decode("utf-8", "replace"))
        except FileNotFoundError:
            return ""

    def flush(self) -> None:
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
            self._timer = None
            if not self._start:
                return
            text = self._snapshot()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            pending = self.path.with_suffix(".tmp")
            pending.write_text(text, encoding="utf-8", newline="")
            pending.replace(self.path)
        except OSError as error:
            logging.getLogger(__name__).warning(
                "Could not save %s: %s", self.path.name, error.strerror
            )
