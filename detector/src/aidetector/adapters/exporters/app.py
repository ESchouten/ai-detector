"""Alerts for the phones that have the app. The application that started this
detector gives them to each phone, in its language and wherever it is."""

import base64
from collections.abc import Callable, Sequence
from datetime import timedelta
from math import ceil

from aidetector.adapters.exporters.metadata import event_metadata
from aidetector.adapters.media import MediaError
from aidetector.adapters.media.event_media import EventMedia
from aidetector.adapters.media.video import encode_video
from aidetector.application.ports import DeliveryError
from aidetector.contract.messages import Alert, AlertClip
from aidetector.domain.models import DetectionEvent, EventResult, Observation

type TellPhones = Callable[[Alert | AlertClip], None]

PADDING = 0.3
"""The share around what was found that is shown with it."""
# A push service takes 4 kB at a time, so a clip is short and small.
CLIP_LASTS = timedelta(seconds=8)
CLIP_FRAMES = 64
CLIP_WIDTH = 426
CLIP_MAX = 40_000


def _around_best(event: DetectionEvent) -> Sequence[Observation]:
    """The seconds around the best picture, with no more frames than a clip has."""
    best = event.best
    start = max(event.start, min(best.date - CLIP_LASTS / 2, event.end - CLIP_LASTS))
    shown = [
        one for one in event.observations if start <= one.date <= start + CLIP_LASTS
    ]
    every = ceil(len(shown) / CLIP_FRAMES)
    # What was found in the best one says which part of the picture is shown.
    at = next(index for index, one in enumerate(shown) if one is best)
    return shown[at % every :: every]


class AppExporter:
    def __init__(self, tell: TellPhones, media: EventMedia):
        self.tell = tell
        self.media = media

    def export(self, result: EventResult) -> None:
        event, individuals = result.event, result.individuals
        try:
            picture = self.media.crop(event, PADDING, individuals)
            if picture is None:
                picture = self.media.annotated(event, individuals)
            metadata = event_metadata(result, event.best.date.isoformat())
            jpeg = base64.b64encode(picture).decode()
            self.tell(Alert(event=metadata, jpeg=jpeg))
            clip = encode_video(
                _around_best(event),
                width=CLIP_WIDTH,
                crf=32,
                padding=PADDING,
                data_max=CLIP_MAX,
                plot=False,
            )
        except MediaError as error:
            raise DeliveryError(str(error)) from error
        mp4 = base64.b64encode(clip).decode()
        self.tell(AlertClip(event_id=result.id, mp4=mp4))
