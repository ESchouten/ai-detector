"""Threads for the work that detection does not wait for."""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Lock

from aidetector.application.ports import IdentificationUnavailable

logger = logging.getLogger(__name__)
# While more jobs than this wait, there is no time for those that can be left out.
WAITING_MAX = 4


class Worker:
    """One thread that does its jobs in order and logs those that fail."""

    def __init__(self, name: str, what: str):
        self._thread = ThreadPoolExecutor(1, thread_name_prefix=name)
        self._what = what
        self._waiting = 0
        self._lock = Lock()

    @property
    def free(self) -> bool:
        """Whether it has time for a job that can be left out."""
        return self._waiting < WAITING_MAX

    def submit[T](self, job: Callable[[], T]) -> Future[T]:
        with self._lock:
            self._waiting += 1
        future = self._thread.submit(job)
        future.add_done_callback(self._done)
        return future

    def _done(self, future: Future) -> None:
        with self._lock:
            self._waiting -= 1
        error = future.exception()
        if isinstance(error, IdentificationUnavailable):
            logger.error("%s failed: %s", self._what, error)
        elif error is not None:
            logger.error("%s failed", self._what, exc_info=error)

    def flush(self) -> None:
        """Wait for the jobs submitted so far."""
        self._thread.submit(lambda: None).result()

    def close(self) -> None:
        # What waits can still submit a job of its own.
        self.flush()
        self._thread.shutdown()
