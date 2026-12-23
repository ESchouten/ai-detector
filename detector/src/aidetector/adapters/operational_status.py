"""Versioned launcher protocol. Human logs remain independent of these records."""

from datetime import UTC, datetime
from threading import Lock
from time import monotonic
from typing import TextIO

from aidetector.application.ports import StatusEvent
from aidetector.contract.status import STATUS_PREFIX, StatusRecord


class JsonStatusReporter:
    def __init__(self, output: TextIO):
        self.output = output
        self._lock = Lock()
        self._last_sent: dict[tuple[str, str | None, str | None], float] = {}

    def __call__(self, event: StatusEvent) -> None:
        # Captures and delivery workers report concurrently. Keep each record
        # intact and bound per-frame traffic without delaying the first frame.
        with self._lock:
            now = monotonic()
            key = (event.kind, event.camera, event.detector)
            if event.kind in {
                "frame",
                "inference",
                "processed",
                "offline",
                "waiting_delivery",
            }:
                previous = self._last_sent.get(key)
                if previous is not None and now - previous < 1:
                    return
                self._last_sent[key] = now
            record = StatusRecord(
                event=event.kind,
                at=datetime.now(UTC),
                camera=event.camera,
                message=event.message,
                detector=event.detector,
                destination=event.destination,
            )
            # Whatever encoding the output has, ASCII survives it.
            line = record.model_dump_json(exclude_none=True, ensure_ascii=True)
            self.output.write(f"{STATUS_PREFIX}{line}\n")
            self.output.flush()
