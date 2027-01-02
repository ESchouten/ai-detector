import argparse
import ctypes
import json
import logging
import os
import signal
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path
from threading import Event, Thread

from aidetector.adapters.diagnostics import diagnostic_logging, log_environment
from aidetector.application.ports import StatusEvent
from aidetector.configuration.settings import Config, ConfigurationError, load_config
from aidetector.contract.messages import Command, Happened, Known, Stop, Watch, Words
from aidetector.runtime import RunStats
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
        "--managed",
        action="store_true",
        help="Exchange messages with the application that starts this detector: status "
        "and live pictures on the output, commands on the input, whose end stops it",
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
    action.add_argument("--helper", help=argparse.SUPPRESS)
    action.add_argument(
        "--serve",
        action="store_true",
        help="Serve the app, which starts and watches the detector (--data-dir, --host, --port)",
    )
    parser.add_argument(
        "--attached",
        action="store_true",
        help="With --serve: stop on `quit` on standard input, or when it closes",
    )
    action.add_argument(
        "--test-vlm",
        type=Path,
        help="Test a VLM connection JSON file with synthetic media",
    )
    parser.add_argument("--host", default="0.0.0.0", help=argparse.SUPPRESS)
    parser.add_argument("--port", type=int, help=argparse.SUPPRESS)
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


def _tool(args: argparse.Namespace) -> int | None:
    """What is asked besides detecting, which needs no configuration."""
    if args.helper is not None:
        from aidetector.adapters.inference.helper import main as run_task

        return run_task(args.helper)
    if args.serve:
        from aidetector.server.main import serve

        data = args.data_dir.expanduser().resolve() if args.data_dir else None
        return serve(data, args.host, args.port, args.attached)
    if args.test_vlm is not None:
        from aidetector.adapters.vlm import run_check

        return run_check(args.test_vlm)
    return None


def main(argv: list[str] | None = None) -> int:
    args = _arguments(argv)
    if getattr(sys, "frozen", False):
        import certifi

        # A packaged Python does not find the certificates of the system.
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    if certificates := os.environ.get("SSL_CERT_FILE"):
        # Requests has a variable of its own for the same.
        os.environ.setdefault("REQUESTS_CA_BUNDLE", certificates)
    # NumPy's matrix library and OpenMP otherwise start a thread per processor
    # core: on a multi-camera host they oversubscribe the cameras and spin.
    for variable in (
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OMP_NUM_THREADS",
    ):
        os.environ.setdefault(variable, "2")
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    # OpenCV otherwise opens one camera at a time, so that all others wait ten
    # seconds for one that does not answer. FFmpeg itself needs no such lock.
    os.environ["OPENCV_FFMPEG_IS_THREAD_SAFE"] = "1"
    if sys.platform == "win32":
        # Its FFmpeg there reads the variables of another C library than Python's.
        ctypes.cdll.msvcrt._putenv(b"OPENCV_FFMPEG_IS_THREAD_SAFE=1")
    # Ultralytics would otherwise install packages that it misses.
    os.environ["ULTRALYTICS_SKIP_REQUIREMENTS_CHECKS"] = "1"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    # And look for the internet at every start, which takes 20 seconds when that is
    # down, and tell Google Analytics every 30 seconds how a model is used.
    os.environ["YOLO_OFFLINE"] = "true"
    if (status := _tool(args)) is not None:
        return status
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


def _managed(
    run: Callable[..., tuple[RunStats, ...]], directory: Path
) -> tuple[RunStats, ...]:
    """Run under the application that started this process."""
    from aidetector.adapters.exporters.telegram import Wording
    from aidetector.adapters.individuals.outside import OutsideSystems
    from aidetector.adapters.inference.model_assets import ModelUnavailable
    from aidetector.adapters.live_view import LiveView
    from aidetector.adapters.pipe import Pipe, follow, own_output

    stop_requested = Event()
    pipe = Pipe(own_output())
    view = LiveView(pipe.send_newest)
    outside = OutsideSystems(directory / "individuals")
    wording = Wording(facts=outside.facts)

    def obey(command: Command) -> None:
        match command:
            case Stop():
                stop_requested.set()
            case Watch(pictures=pictures, frames=frames):
                view.watch(pictures, frames)
            case Happened():
                outside.happened(command)
            case Known():
                outside.know(command)
            case Words():
                wording.words = command

    Thread(
        target=follow, args=(sys.stdin, obey), name="application", daemon=True
    ).start()
    with pipe.open():
        try:
            return run(stop_requested, pipe.report, view, outside, wording, pipe.send)
        except ModelUnavailable as error:
            pipe.report(
                StatusEvent(
                    "preparation_failed", reason=error.reason, detail=error.detail
                )
            )
            raise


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
        log_environment()
        logger.info(
            "Execution settings: provider=%s; windows_ml=%s; opset=%d; managed=%s; health=%s",
            config.onnx.provider or "automatic",
            config.onnx.winml,
            config.onnx.opset,
            args.managed,
            config.health is not None,
        )
        from aidetector.bootstrap import run_application

        run = partial(
            run_application,
            config,
            config_path.parent,
            directory,
            prefer_tensorrt=args.prefer_tensorrt,
        )
        stats = _managed(run, directory) if args.managed else run()
        logger.info(
            "Processing finished: %d event(s), %d skipped, %d delivery failure(s), %d validation failure(s)",
            sum(item.events for item in stats),
            sum(item.skipped for item in stats),
            sum(item.delivery_failures for item in stats),
            sum(item.validation_failures for item in stats),
        )
        # The application already shows each failed delivery; a requested stop is not one.
        if args.managed:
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
