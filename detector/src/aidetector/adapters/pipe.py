"""The connection with the application that started this detector: messages on
the detector's output and input, as `contract.messages` defines them."""

import logging
import os
import sys
from collections import deque
from collections.abc import Callable, Generator, Hashable, Iterable
from contextlib import contextmanager
from datetime import UTC, datetime
from threading import Condition, Thread
from time import monotonic
from typing import BinaryIO

from pydantic import ValidationError

from aidetector.application.ports import StatusEvent, StatusKind
from aidetector.contract.messages import COMMANDS, Command, StatusRecord, Stop
from aidetector.contract.shape import Shape

logger = logging.getLogger(__name__)
# Reported with every picture, or while nothing else happens: once a second is enough.
_FREQUENT: frozenset[StatusKind] = frozenset(
    {"frame", "inference", "processed", "offline", "waiting_delivery"}
)
# What an application that stopped reading may leave unread, and how many
# seconds stopping waits for it.
_KEPT = 10_000
_LAST_WORDS = 5.0


def own_output() -> BinaryIO:
    """The process's output, for messages alone. Whatever else is printed,
    also by a library, goes where the log goes."""
    sys.stdout.flush()
    output = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    return output


class Pipe:
    """Whoever has something to tell only leaves it here, so an application
    that reads slowly never holds up a camera or an event."""

    def __init__(self, output: BinaryIO):
        self._output = output
        self._reported: dict[tuple[StatusKind, str | None, str | None], float] = {}
        self._records: deque[Callable[[], Shape]] = deque(maxlen=_KEPT)
        self._newest: dict[Hashable, Callable[[], Shape]] = {}
        self._closed = False
        self._changed = Condition()

    def report(self, event: StatusEvent) -> None:
        """Tell how far detection is."""
        now = monotonic()
        with self._changed:
            if event.kind in _FREQUENT:
                key = (event.kind, event.camera, event.detector)
                if now - self._reported.get(key, float("-inf")) < 1:
                    return
                self._reported[key] = now
        self.send(
            StatusRecord(
                event=event.kind,
                at=datetime.now(UTC),
                camera=event.camera,
                reason=event.reason,
                detail=event.detail,
                detector=event.detector,
                destination=event.destination,
            )
        )

    def send(self, message: Shape) -> None:
        """Send a message after those before it."""
        with self._changed:
            self._records.append(lambda: message)
            self._changed.notify()

    def send_newest(self, key: Hashable, message: Callable[[], Shape]) -> None:
        """Send a message, made when its turn comes, unless a newer one with
        the same key replaces it before that."""
        with self._changed:
            self._newest[key] = message
            self._changed.notify()

    @contextmanager
    def open(self) -> Generator[None]:
        """Send until closed, and then what must not be missed."""
        # Not joined for ever: an application that hangs must not keep this process.
        writer = Thread(target=self._write, name="pipe", daemon=True)
        writer.start()
        try:
            yield
        finally:
            with self._changed:
                self._closed = True
                self._changed.notify()
            writer.join(_LAST_WORDS)

    def _next(self) -> Callable[[], Shape] | None:
        with self._changed:
            self._changed.wait_for(
                lambda: bool(self._records or self._newest) or self._closed
            )
            if self._records:
                return self._records.popleft()
            if self._closed:
                return None
            return self._newest.pop(next(iter(self._newest)))

    def _write(self) -> None:
        while (message := self._next()) is not None:
            try:
                line = message().model_dump_json()
            except Exception:
                logger.exception("A live picture could not be made")
                continue
            try:
                self._output.write(line.encode() + b"\n")
                self._output.flush()
            except OSError as error:
                # The application is gone; its closed input stops the detector.
                logger.warning("The application can no longer be told: %s", error)
                return


def follow(lines: Iterable[str], obey: Callable[[Command], None]) -> None:
    """Do what the application asks, until it asks to stop or is gone."""
    for line in lines:
        try:
            command = COMMANDS.validate_json(line)
        except ValidationError as error:
            logger.warning("The application asked something unknown: %s", error)
            continue
        if isinstance(command, Stop):
            logger.info("The application asked to stop")
            break
        obey(command)
    else:
        logger.warning("The application is gone (its connection closed); stopping")
    obey(Stop())
