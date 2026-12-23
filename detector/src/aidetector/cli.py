import argparse
import json
import logging
import os
import signal
import sys
from pathlib import Path
from threading import Event, Thread
from typing import TextIO

from aidetector.adapters.diagnostics import diagnostic_logging, log_environment
from aidetector.application.ports import ReportStatus, ignore_status
from aidetector.configuration.settings import Config, ConfigurationError, load_config
from aidetector.version import REF_NAME, TYPE

logger = logging.getLogger(__name__)


def default_config_path() -> Path:
    directory = (
        Path(sys.executable).parent if getattr(sys, "frozen", False) else Path.cwd()
    )
    return directory / "config.json"


def initial_config() -> dict:
    return {
        "$schema": f"https://raw.githubusercontent.com/ESchouten/ai-detector/{REF_NAME}/config/config.schema.json",
        "cameras": {"entrance": {"source": "video.mp4"}},
        "detectors": {
            "people": {
                "cameras": {"entrance": {}},
                "yolo": {"model": "yolo11n.pt", "confidence": 0.5, "frames_min": 3},
                "exporters": {"disk": {}},
            }
        },
    }


def _interrupt(signum: int, frame: object) -> None:
    raise KeyboardInterrupt


def _read_stop_request(stream: TextIO, stopped: Event) -> None:
    for line in stream:
        if line.strip() == "stop":
            logger.info("Launcher sent an explicit stop command")
            break
    else:
        logger.warning("Launcher control connection closed (EOF); stopping detector")
    stopped.set()


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect and validate events in video sources."
    )
    parser.add_argument(
        "--config", type=Path, default=default_config_path(), help="Configuration file"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Runtime data directory (defaults to the config directory)",
    )
    parser.add_argument(
        "--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO"
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {REF_NAME} ({TYPE})"
    )
    parser.add_argument(
        "--control-stdin",
        action="store_true",
        help="Gracefully stop on a 'stop' line or EOF from the parent application",
    )
    parser.add_argument(
        "--status-json",
        action="store_true",
        help="Emit versioned operational status records for the application launcher",
    )
    parser.add_argument(
        "--live-preview",
        action="store_true",
        help="Publish the latest detection boxes only while the web application has a live viewer",
    )
    parser.add_argument(
        "--prefer-tensorrt", action="store_true", help=argparse.SUPPRESS
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--check-config",
        action="store_true",
        help="Validate configuration without starting detection",
    )
    action.add_argument(
        "--init-config",
        action="store_true",
        help="Create an offline example configuration without overwriting a file",
    )
    action.add_argument(
        "--prepare-windows-ml", nargs="?", const="", help=argparse.SUPPRESS
    )
    action.add_argument("--probe-onnx-provider", help=argparse.SUPPRESS)
    action.add_argument("--compile-onnx-model", type=Path, help=argparse.SUPPRESS)
    action.add_argument(
        "--test-vlm",
        type=Path,
        help="Test a VLM connection JSON file with synthetic media",
    )
    return parser.parse_args(argv)


def _init_config(config_path: Path) -> int:
    try:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        with config_path.open("x", encoding="utf-8") as output:
            json.dump(initial_config(), output, indent=2)
            output.write("\n")
    except OSError as error:
        print(f"Cannot create configuration: {error}", file=sys.stderr)
        return 2
    print(f"Created {config_path}. Set your cameras and detectors before running.")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _arguments(argv)
    if getattr(sys, "frozen", False):
        import certifi

        # Connection checks and monitoring use the same bundled HTTPS roots.
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    # LiteLLM downloads its price list when imported unless told to use the copy
    # it ships with; the AI check never prices a call, and farms may be offline.
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "true")
    # NumPy's matrix library otherwise starts a thread per processor core: on a
    # large computer the identities' threshold calculation then takes them all
    # and the cameras wait. Two make it about 15% slower than four on four cores.
    for variable in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(variable, "2")
    if args.prepare_windows_ml is not None:
        from aidetector.adapters.inference.windows_ml import run_helper

        return run_helper(args.prepare_windows_ml or None)
    if args.probe_onnx_provider is not None:
        from aidetector.adapters.inference.provider_probe import run_probe

        return run_probe(args.probe_onnx_provider)
    if args.compile_onnx_model is not None:
        from aidetector.adapters.inference.compiled_models import run_helper

        return run_helper(args.compile_onnx_model)
    if args.test_vlm is not None:
        from aidetector.adapters.vlm import run_check

        return run_check(args.test_vlm)
    config_path = args.config.expanduser().resolve()
    if args.init_config:
        return _init_config(config_path)
    try:
        config = load_config(config_path)
    except ConfigurationError as error:
        print(str(error), file=sys.stderr)
        return 2
    if args.check_config:
        print(f"Configuration valid: {len(config.detectors)} detector(s)")
        return 0

    directory = (
        args.data_dir.expanduser().resolve() if args.data_dir else config_path.parent
    )
    with diagnostic_logging(config, directory, args.log_level):
        return _run(args, config, config_path, directory)


def _run(
    args: argparse.Namespace, config: Config, config_path: Path, directory: Path
) -> int:
    previous_signal = signal.signal(signal.SIGTERM, _interrupt)
    try:
        logger.info(
            "Starting AI Detector %s (%s): %d detector(s)",
            REF_NAME,
            TYPE,
            len(config.detectors),
        )
        logger.info("Configuration: %s; data directory: %s", config_path, directory)
        if getattr(sys, "frozen", False):
            # PyInstaller selects a fresh temporary font cache on every launch.
            # Matplotlib stores bundled font paths relatively, so reuse is safe.
            os.environ["MPLCONFIGDIR"] = str(directory / "cache" / "matplotlib")
        log_environment()
        logger.info(
            "Execution settings: provider=%s; windows_ml=%s; opset=%d; live_preview=%s; launcher_control=%s; health=%s",
            config.onnx.provider or "automatic",
            config.onnx.winml,
            config.onnx.opset,
            args.live_preview,
            args.control_stdin,
            config.health is not None,
        )
        from aidetector.bootstrap import run_application

        stop_requested = None
        if args.control_stdin:
            stop_requested = Event()
            Thread(
                target=_read_stop_request,
                args=(sys.stdin, stop_requested),
                name="launcher-control",
                daemon=True,
            ).start()
        report_status: ReportStatus = ignore_status
        if args.status_json:
            from aidetector.adapters.operational_status import JsonStatusReporter

            report_status = JsonStatusReporter(sys.stdout)
        stats = run_application(
            config,
            config_path.parent,
            directory,
            stop_requested,
            report_status,
            live_preview=args.live_preview,
            prefer_tensorrt=args.prefer_tensorrt,
        )
        logger.info(
            "Processing finished: %d event(s), %d skipped, %d delivery failure(s), %d validation failure(s)",
            sum(item.events for item in stats),
            sum(item.skipped for item in stats),
            sum(item.delivery_failures for item in stats),
            sum(item.validation_failures for item in stats),
        )
        # The app already shows each failed delivery; a requested stop is not a failure.
        if args.control_stdin:
            return 0
        return 1 if any(item.failed for item in stats) else 0
    except KeyboardInterrupt:
        logger.info("Shutdown completed")
        return 0
    except Exception:
        logger.exception("Detector stopped after an application error")
        return 1
    finally:
        signal.signal(signal.SIGTERM, previous_signal)
