"""What the server and the detector say, kept for support without secrets."""

from __future__ import annotations

import logging
import re
import threading
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

_HIDDEN = (
    # Passwords and keys among the parameters of an address.
    (
        re.compile(
            r"((?:^|[?&;/])(?:user(?:name)?|pass(?:word)?|pwd|token|key|api_key)=)[^&;\s]+",
            re.IGNORECASE,
        ),
        r"\1***",
    ),
    # A name and password in front of a host.
    (
        re.compile(r"(\b[a-z][a-z0-9+.-]*://)[^/\s:@]+:[^/\s]+@", re.IGNORECASE),
        r"\1***:***@",
    ),
    (re.compile(r"(\b[a-z][a-z0-9+.-]*://)[^/\s:@]+@", re.IGNORECASE), r"\1***@"),
    (re.compile(r"\bbot\d+:[A-Za-z0-9_-]+"), "bot***"),
    (re.compile(r"(pairing code[^\d\n]*)\d{6}", re.IGNORECASE), r"\1***"),
)
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def redact(text: str) -> str:
    """Without logins, keys, bot tokens and pairing codes."""
    for secret, shown in _HIDDEN:
        text = secret.sub(shown, text)
    return text


def without_colours(text: str) -> str:
    """Without what makes a terminal show it in colour."""
    return _ANSI.sub("", text)


class _WithoutSecrets(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


def log_to(directory: Path) -> None:
    """The server's own log: the console, and server.log for diagnostics."""
    directory.mkdir(parents=True, exist_ok=True)
    file = RotatingFileHandler(
        directory / "server.log", maxBytes=2_000_000, backupCount=2, encoding="utf-8"
    )
    handlers = [logging.StreamHandler(), file]
    for handler in handlers:
        handler.setFormatter(
            _WithoutSecrets("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
    # The ONVIF library sets up logging of its own as it is imported.
    logging.basicConfig(level=logging.INFO, handlers=handlers, force=True)


START = 32 * 1024
LATEST = 96 * 1024
WRITTEN_EVERY = 60.0
OMITTED = "\n\n[Earlier activity left out: this is how it started, and the latest.]\n\n"


class Transcript:
    """What the detector says since monitoring was switched on: how it started
    and the latest, in a file that is written anew once a minute at most.
    logs/detector.log has every line at once."""

    def __init__(self, path: Path):
        self.path = path
        self._start = ""
        self._latest = ""
        self._omitted = False
        self._changing = threading.Lock()
        self._writing: threading.Timer | None = None

    def begin(self) -> None:
        with self._changing:
            self._start, self._latest, self._omitted = "", "", False
        self.note("Starting monitoring")

    def resume(self) -> None:
        """Goes on after what was said before the server started."""
        with self._changing:
            self._start = self._saved()[-START:]
        self.note("Resuming monitoring after the server started")

    def note(self, line: str) -> None:
        """A line of the server's own, with the time."""
        now = datetime.now(UTC).isoformat(timespec="milliseconds")
        self.append(f"{now} {line}\n")

    def append(self, text: str) -> None:
        said = redact(without_colours(text))
        with self._changing:
            room = max(0, START - len(self._start))
            self._start += said[:room]
            self._latest += said[room:]
            if len(self._latest) > LATEST:
                _, _, self._latest = self._latest[-LATEST:].partition("\n")
                self._omitted = True
            if not self._writing:
                self._writing = threading.Timer(WRITTEN_EVERY, self.flush)
                self._writing.daemon = True
                self._writing.start()

    def read(self) -> str:
        with self._changing:
            return self._text() or self._saved()

    def _text(self) -> str:
        return self._start + (OMITTED if self._omitted else "") + self._latest

    def _saved(self) -> str:
        try:
            return redact(self.path.read_text("utf-8", "replace"))
        except FileNotFoundError:
            return ""

    def flush(self) -> None:
        with self._changing:
            if self._writing:
                self._writing.cancel()
                self._writing = None
            text = self._text()
        if not text:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            pending = self.path.with_suffix(".tmp")
            pending.write_text(text, encoding="utf-8", newline="")
            pending.replace(self.path)
        except OSError as error:
            logging.getLogger(__name__).warning(
                "Could not save %s: %s", self.path.name, error.strerror
            )
