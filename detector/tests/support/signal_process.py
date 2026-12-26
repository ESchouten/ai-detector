"""Controlled input for the CLI's real process/signal lifecycle test."""

import sys
from datetime import datetime
from pathlib import Path
from threading import Event

import numpy as np

from aidetector import bootstrap
from aidetector.application.delivery import Destination, EventDelivery
from aidetector.application.pipeline import DetectionPipeline
from aidetector.application.ports import DeliveryError, SourceBatch
from aidetector.cli import main
from aidetector.domain.models import Frame, Observation
from aidetector.domain.policy import Cooldown, EventPolicy, ExportPolicy
from aidetector.runtime import DetectorWorker, run_detectors


class HoldingSource:
    def __init__(self, health):
        self.health = health
        self.stopped = Event()

    def batches(self):
        yield SourceBatch(
            {"camera": (Frame(datetime.now(), np.zeros((8, 8, 3), dtype=np.uint8)),)}
        )
        assert self.health.started.wait(10), "Health monitor did not start"
        Path("ready").touch()
        if not self.stopped.wait(10):
            raise TimeoutError("The test did not request shutdown")

    def close(self):
        self.stopped.set()


class Detector:
    def detect(self, frames):
        frame = frames["camera"][0]
        return {"camera": (Observation(frame.date, frame.image, {"cow": 0.9}),)}


class Exporter:
    def export(self, result):
        Path("flushed").write_text(result.validation.status.value)
        if sys.argv[1] == "failure":
            raise DeliveryError("Delivery failed during shutdown")


class Health:
    def __init__(self):
        self.started = Event()
        self.stopped = Event()

    def run(self):
        self.started.set()
        assert self.stopped.wait(10), "Health monitor was not stopped by the signal"
        Path("health-stopped").touch()

    def stop(self):
        self.stopped.set()


def run(
    config,
    config_directory,
    data_directory,
    stop_requested=None,
    report_status=None,
    view=None,
    outside=None,
    wording=None,
    prefer_tensorrt=False,
):
    health = Health()
    worker = DetectorWorker(
        HoldingSource(health),
        DetectionPipeline(Detector(), lambda _: EventPolicy(min_frames=1)),
        EventDelivery(
            "detector-1",
            (Destination("archive", Exporter(), ExportPolicy()),),
            Cooldown(),
        ),
    )
    return run_detectors((worker,), health, stop_requested)


bootstrap.run_application = run
raise SystemExit(main(["--config", "config.json", *sys.argv[2:]]))
