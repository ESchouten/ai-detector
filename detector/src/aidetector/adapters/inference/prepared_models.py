"""The models made for this computer out of the ones in the settings."""

import errno
import hashlib
import json
import logging
import shutil
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter, time
from typing import Any

from aidetector.application.ports import ReportStatus, StatusEvent, ignore_status

logger = logging.getLogger(__name__)
RETRY_DELAY = 86400.0

# Leaves a model in the empty folder that it is given.
type Make = Callable[[Path], None]


def content_key(identity: dict[str, Any], source: Path) -> str:
    """Names a model after what it is made with and the contents it is made of."""
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode())
    with source.open("rb") as model:
        return hashlib.file_digest(model, lambda: digest).hexdigest()


class PreparedModels:
    """Each model in a folder that is named after everything it depends on, and
    that is there complete or not at all.

    Some are needed before monitoring can start. Others only make it faster:
    those are made in the background, one after the other, while monitoring
    runs without them, and used from its next start.
    """

    def __init__(
        self,
        folder: Path,
        report_status: ReportStatus = ignore_status,
        stop: Event | None = None,
        version: str = "",
    ):
        self.folder = folder
        self.stop = stop if stop is not None else Event()
        self._report_status = report_status
        self._version = version
        # By folder: detectors can share a model.
        self._waiting: dict[Path, Make] = {}
        self._worker = Thread(target=self._make_waiting, name="model-preparation")

    def needed(self, key: str, make: Make) -> Path:
        """The folder of a model that monitoring cannot do without."""
        folder = self.folder / key
        if folder.is_dir():
            logger.info("Prepared model found: %s", folder)
        else:
            self._make(folder, make)
        return folder

    def faster(self, key: str, make: Make, *, now: bool = False) -> Path | None:
        """The folder of a model that monitoring can do without, or None until it
        is made: `now`, or after `start`. A model that could not be made or used
        is tried again after a day, or by another version of the application."""
        folder = self.folder / key
        failure = _failure(folder)
        if failure.is_file():
            version, _, reason = failure.read_text(encoding="utf-8").partition("\n")
            recent = time() - failure.stat().st_mtime < RETRY_DELAY
            if recent and version == self._version:
                logger.warning(
                    "Monitoring goes on without %s, which failed less than a day ago: %s",
                    folder,
                    reason,
                )
                return None
            shutil.rmtree(folder, ignore_errors=True)
        if folder.is_dir():
            logger.info("Prepared model found: %s", folder)
            return folder
        if now:
            return folder if self._try(folder, make) else None
        self._waiting[folder] = make
        return None

    def reject(self, folder: Path, reason: str) -> None:
        """Do without a model that does not open here."""
        logger.warning("Monitoring goes on without %s: %s", folder, reason)
        self._remember(folder, reason)

    def _remember(self, folder: Path, reason: str) -> None:
        _failure(folder).write_text(f"{self._version}\n{reason}", encoding="utf-8")

    def start(self) -> None:
        if self._waiting:
            self._worker.start()

    def close(self) -> None:
        self.stop.set()
        if self._worker.ident is not None:
            self._worker.join()

    def _make_waiting(self) -> None:
        try:
            made = [self._try(folder, make) for folder, make in self._waiting.items()]
        except KeyboardInterrupt:
            return
        except Exception:
            # Monitoring does not depend on this thread.
            logger.exception("Preparing models in the background failed")
            return
        if any(made) and not self.stop.is_set():
            logger.info("Models are ready for the next start of monitoring")
            self._report_status(StatusEvent("models_ready"))

    def _try(self, folder: Path, make: Make) -> bool:
        failure = _failure(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        # An attempt that ends this process is not repeated at every start.
        self._remember(folder, "The last attempt did not end")
        try:
            self._make(folder, make)
        except KeyboardInterrupt:
            failure.unlink()
            raise
        except (OSError, RuntimeError) as error:
            self.reject(folder, str(error))
            return False
        failure.unlink()
        return True

    def _make(self, folder: Path, make: Make) -> None:
        started = perf_counter()
        self.folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.folder, prefix="preparing-") as directory:
            pending = Path(directory)
            make(pending)
            try:
                pending.rename(folder)
            except OSError as error:
                # Another process may have made the same model.
                if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise
        logger.info("Model prepared in %.0fs: %s", perf_counter() - started, folder)


def _failure(folder: Path) -> Path:
    return folder.with_name(f"{folder.name}.failed")
