"""Useful startup context and bounded log files, without dumping configuration secrets."""

import hashlib
import json
import logging
import os
import platform
import re
import ssl
import sys
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from logging.handlers import RotatingFileHandler
from pathlib import Path
from urllib.parse import urlsplit

from aidetector.configuration.common import source_kind
from aidetector.configuration.settings import Config

logger = logging.getLogger(__name__)
_URL = re.compile(r"(?:https?|rtsps?|tcp|udp)://[^\s\"'<>]+", re.IGNORECASE)
# Header values this short are settings such as "2" or "gzip", and replacing them would
# garble every log line; a header named like a credential is redacted whatever its length.
_SHORT_HEADER = 8
_CREDENTIAL_HEADER = re.compile(r"auth|cookie|key|token|secret|password", re.IGNORECASE)
_FORMAT = "%(asctime)s %(levelname)s [%(threadName)s] %(name)s: %(message)s"


def resource_label(value: str) -> str:
    if "://" not in value:
        return Path(value).name
    # Model URLs and third-party exception text have not necessarily been validated.
    try:
        url = urlsplit(value)
        host = url.hostname or "unknown-host"
        authority = f"[{host}]" if ":" in host else host
        if url.port is not None:
            authority += f":{url.port}"
    except ValueError:
        return "<invalid URL>"
    # Paths can contain tokens too (for example Telegram's bot API).
    return f"{url.scheme}://{authority}"


def _secrets(config: Config) -> tuple[str, ...]:
    connections = config.ai_connections.values()
    values = {
        *(connection.key or "" for connection in connections),
        *(recipient.token for recipient in config.recipients.values()),
    }
    headers = [connection.headers for connection in connections]
    for detector in config.detectors.values():
        for exporter in detector.exporters.webhook:
            values.add(exporter.token or "")
            headers.append(exporter.headers or {})
    if config.alarm is not None:
        values.add(config.alarm.topic)
    if config.providers.agrigate is not None:
        values.add(config.providers.agrigate.token or "")
    if config.health is not None:
        headers.append(config.health.headers or {})
    for fields in headers:
        for name, value in fields.items():
            if len(value) >= _SHORT_HEADER or _CREDENTIAL_HEADER.search(name):
                values.add(value)
            if name.lower() == "authorization":
                values.add(value.partition(" ")[2])
    return tuple(sorted(filter(None, values), key=len, reverse=True))


class DiagnosticFormatter(logging.Formatter):
    def __init__(self, secrets: tuple[str, ...]):
        super().__init__(_FORMAT)
        self.secrets = secrets

    def format(self, record: logging.LogRecord) -> str:
        # Sanitize the formatted traceback as well as the ordinary message.
        text = super().format(record)
        text = _URL.sub(lambda match: resource_label(match.group()), text)
        for secret in self.secrets:
            text = text.replace(secret, "[redacted]")
        return text


@contextmanager
def diagnostic_logging(config: Config, directory: Path, level: str) -> Generator[None]:
    root = logging.getLogger()
    previous_level = root.level
    formatter = DiagnosticFormatter(_secrets(config))
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root.addHandler(console)
    root.setLevel(level)
    file_handler = None
    try:
        path = directory / "logs" / "detector.log"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                path, maxBytes=2 * 1024 * 1024, backupCount=5, encoding="utf-8"
            )
        except OSError:
            logger.warning(
                "Could not open diagnostic log %s; using console logging",
                path,
                exc_info=True,
            )
        else:
            file_handler.setFormatter(formatter)
            root.addHandler(file_handler)
            logger.info("Diagnostic log: %s", path)
        yield
    finally:
        for handler in (console, file_handler):
            if handler is not None:
                root.removeHandler(handler)
                handler.close()
        root.setLevel(previous_level)


def memory_in_use() -> str:
    """By the program, the computer and its card, for the log: what it says as
    each model opens tells what every part of the program takes."""
    import psutil

    program, computer = psutil.Process(), psutil.virtual_memory()
    used = {"program": program.memory_info().rss}
    if sys.platform == "linux":
        used["in swap"] = program.memory_full_info().swap
    used["computer"] = computer.total - computer.available
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        free, total = torch.cuda.mem_get_info()
        used |= {"card": total - free, "PyTorch": torch.cuda.memory_reserved()}
    return "memory in MB: " + ", ".join(
        f"{user} {size / 2**20:.0f}" for user, size in used.items()
    )


def log_environment() -> None:
    logger.info(
        "Runtime: Python %s; %s %s; OS version=%s; architecture=%s; packaged=%s; pid=%d",
        platform.python_version(),
        platform.system(),
        platform.release(),
        platform.version(),
        platform.machine(),
        bool(getattr(sys, "frozen", False)),
        os.getpid(),
    )
    trust = ssl.get_default_verify_paths()
    certificate = os.environ.get("SSL_CERT_FILE", trust.openssl_cafile)
    logger.info(
        "HTTPS trust: %s; CA file=%s; file exists=%s; CA directory=%s",
        ssl.OPENSSL_VERSION,
        certificate,
        Path(certificate).is_file(),
        os.environ.get("SSL_CERT_DIR", trust.openssl_capath),
    )
    libraries = {}
    for name in (
        "ultralytics",
        "torch",
        "coremltools",
        "opencv-python",
        "onnxruntime",
        "onnxruntime-gpu",
        "onnxruntime-windowsml",
        "wasdk-microsoft-windows-ai-machinelearning",
        "winrt-runtime",
        "certifi",
    ):
        try:
            libraries[name] = version(name)
        except PackageNotFoundError:
            # Optional runtimes and distributions without copied package metadata.
            continue
    logger.info("Installed library versions: %s", json.dumps(libraries, sort_keys=True))


def log_detector_configuration(
    config: Config, detector: str, addresses: Mapping[str, str]
) -> None:
    settings = config.detectors[detector]
    # Explicit inclusion keeps future credential fields out of support logs.
    summary = {
        "cameras": [
            {
                "id": camera,
                "kind": source_kind(address),
                "address": resource_label(address),
            }
            for camera, address in addresses.items()
        ],
        "classes_off": settings.classes_off,
        "capture": settings.detection.model_dump(),
        "yolo": None
        if settings.yolo is None
        else {
            **settings.yolo.model_dump(
                include={
                    "task",
                    "confidence",
                    "tracking",
                    "time_max",
                    "timeout",
                    "cooldown",
                    "include_trailing_time",
                    "frames_min",
                    "frames_interval",
                    "imgsz",
                }
            ),
            "model": resource_label(settings.yolo.model),
            "model_id": hashlib.sha256(settings.yolo.model.encode()).hexdigest()[:16],
            "contains": None
            if settings.yolo.contains is None
            else {
                **settings.yolo.contains.model_dump(exclude={"model"}),
                "model": resource_label(settings.yolo.contains.model),
            },
        },
        "verification": [
            {
                "models": connection.model,
                **question.model_dump(
                    include={"classes", "strategy", "timeout", "attempts"}
                ),
            }
            for question, connection in config.questions(settings)
        ],
        "alarm": settings.exporters.alarm,
        "app": settings.exporters.app,
        "destinations": {
            kind: [
                exporter.model_dump(
                    include={
                        "confidence",
                        "export_rejected",
                        "strategy",
                        "recipient",
                        "alert_every",
                        "timeout",
                        "include_image",
                        "include_video",
                        "include_crop",
                        "include_plot",
                        "data_type",
                    }
                )
                for exporter in getattr(settings.exporters, kind)
            ]
            for kind in ("disk", "telegram", "webhook")
        },
    }
    logger.info("%s configuration: %s", detector, json.dumps(summary, sort_keys=True))
