"""Find the file of a model, and download one that the settings name by a link."""

import hashlib
import logging
import os
import tempfile
from contextlib import suppress
from pathlib import Path, PurePosixPath
from time import perf_counter
from urllib.parse import urlsplit

from aidetector.adapters.diagnostics import resource_label
from aidetector.application.ports import (
    ReportStatus,
    StatusEvent,
    StatusReason,
    ignore_status,
)

logger = logging.getLogger(__name__)


class ModelUnavailable(RuntimeError):
    """There is no file of a model that the settings name."""

    def __init__(
        self, message: str, reason: StatusReason, detail: str | None = None
    ) -> None:
        super().__init__(message)
        self.reason: StatusReason = reason
        self.detail = detail


def ultralytics_path(path: Path | str) -> str:
    """Ultralytics drops apostrophes from checkpoint paths, as in C:\\Users\\O'Brien.

    The detector runs in its data directory, so a relative path avoids the profile's name.
    """
    if "'" in str(path):
        with suppress(ValueError):  # Another Windows drive.
            return os.path.relpath(path)
    return str(path)


def _download_failure(error: Exception) -> ModelUnavailable:
    # The transport error's own text can contain credentials from the URL.
    import requests

    if isinstance(error, requests.HTTPError) and error.response is not None:
        status = f"HTTP {error.response.status_code}"
        return ModelUnavailable(
            f"The model's server answered {status}", "model_refused", status
        )
    if isinstance(error, requests.exceptions.SSLError):
        return ModelUnavailable(
            "The HTTPS certificate of the model's server could not be verified; "
            "check this computer's date and time",
            "model_untrusted",
        )
    return ModelUnavailable(
        f"The model could not be downloaded ({type(error).__name__}); "
        "check its link and this computer's internet connection",
        "model_unreachable",
    )


def _download(url: str, target: Path) -> None:
    # Keep offline path resolution and module imports free of the HTTP library.
    import requests

    try:
        with requests.get(
            url,
            stream=True,
            # A stalled transfer ends; a slow one may take as long as it needs.
            timeout=(30, 300),
        ) as response:
            response.raise_for_status()
            with target.open("wb") as file:
                for chunk in response.iter_content(2**20):
                    file.write(chunk)
    except requests.RequestException as error:
        raise _download_failure(error) from None
    if not target.stat().st_size:
        raise ModelUnavailable("The model's server sent nothing", "model_unreachable")


def _stock_model(path: Path, report_status: ReportStatus) -> str:
    from ultralytics.utils.downloads import attempt_download_asset

    path.parent.mkdir(parents=True, exist_ok=True)
    report_status(StatusEvent("preparing", reason="downloading_model"))
    # Told to be offline, the SDK gives a broken download up instead of going on with it.
    os.environ.pop("YOLO_OFFLINE", None)
    try:
        found = attempt_download_asset(ultralytics_path(path))
    except ConnectionError as error:
        raise ModelUnavailable(str(error), "model_unreachable") from error
    if not Path(found).is_file():
        raise ModelUnavailable(
            f"{path.name} is neither a file here nor a model of Ultralytics",
            "model_missing",
        )
    return found


def resolve_model_path(
    value: str,
    directory: Path,
    cache: Path,
    report_status: ReportStatus = ignore_status,
) -> str:
    """The file of a model, which is there: a path from `directory`, the name of
    a model of Ultralytics itself, or a link. What is downloaded is kept in
    `cache`. Raises ModelUnavailable when there is none."""
    url = urlsplit(value)
    if url.scheme not in {"http", "https"}:
        path = (directory / Path(value).expanduser()).resolve()
        if path.exists():
            return str(path)
        if Path(value).parent != Path("."):
            raise ModelUnavailable(f"There is no model at {path}", "model_missing")
        kept = cache / value
        return str(kept) if kept.is_file() else _stock_model(kept, report_status)
    name = PurePosixPath(url.path).name
    if not name.endswith((".pt", ".onnx", ".engine")):
        raise ValueError("Model URLs must identify a .pt, .onnx, or .engine file")
    cache = cache / hashlib.sha256(value.encode()).hexdigest()[:16]
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / name
    if target.exists():
        logger.info("Model cache hit: %s (%d bytes)", target, target.stat().st_size)
        return str(target)
    report_status(StatusEvent("preparing", reason="downloading_model"))
    with tempfile.TemporaryDirectory(dir=cache, prefix="download-") as temporary:
        pending = Path(temporary) / name
        started = perf_counter()
        logger.info(
            "Model download started: %s; cache=%s", resource_label(value), target
        )
        _download(value, pending)
        pending.replace(target)
        logger.info(
            "Model download complete: %s; %d bytes in %.2fs",
            target,
            target.stat().st_size,
            perf_counter() - started,
        )
    return str(target)
