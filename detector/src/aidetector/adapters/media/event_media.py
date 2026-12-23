"""The pictures and videos of an event that its destinations and checks use."""

from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Any
from weakref import ReferenceType, ref

from aidetector.adapters.media.images import (
    compress_jpeg,
    crop_observation,
    draw_boxes,
    encode_jpeg,
    observation_image,
)
from aidetector.adapters.media.video import encode_video
from aidetector.configuration.detectors import MediaConfig
from aidetector.domain.models import DetectionEvent, Individual, Pixels


@dataclass(frozen=True)
class Attachment:
    name: str
    filename: str
    content: bytes
    content_type: str


def _jpeg(image: Pixels, data_max: int | None) -> bytes:
    return encode_jpeg(image) if data_max is None else compress_jpeg(image, data_max)


class EventMedia:
    """Makes each of them once for the event that a delivery worker is busy
    with. What is drawn on also shows the individuals, by name where they were."""

    def __init__(self):
        self._event: ReferenceType[DetectionEvent] | None = None
        self._made: dict[Hashable, Any] = {}

    def _of(self, event: DetectionEvent) -> dict[Hashable, Any]:
        """What was made of the event, for as long as there is the event."""
        if self._event is None or self._event() is not event:
            made: dict[Hashable, Any] = {}
            self._event, self._made = ref(event, lambda _: made.clear()), made
        return self._made

    def _once[T](
        self, event: DetectionEvent, key: Hashable, make: Callable[[], T]
    ) -> T:
        made = self._of(event)
        if key not in made:
            made[key] = make()
        return made[key]

    def original(self, event: DetectionEvent, data_max: int | None = None) -> bytes:
        """The event's best picture, in at most `data_max` bytes."""
        return self._once(
            event,
            ("original", data_max),
            lambda: _jpeg(observation_image(event.best), data_max),
        )

    def annotated(
        self,
        event: DetectionEvent,
        individuals: tuple[Individual, ...] = (),
        data_max: int | None = None,
    ) -> bytes:
        """The best picture with its boxes."""
        return self._once(
            event,
            ("annotated", individuals, data_max),
            lambda: _jpeg(draw_boxes(event.best, individuals=individuals), data_max),
        )

    def crop(
        self,
        event: DetectionEvent,
        padding: float,
        individuals: tuple[Individual, ...] = (),
        data_max: int | None = None,
        plot: bool = True,
    ) -> bytes | None:
        """The part of the best picture around its boxes, if it has any."""

        def make() -> bytes | None:
            image = crop_observation(
                event.best, padding=padding, plot=plot, individuals=individuals
            )
            return None if image is None else _jpeg(image, data_max)

        return self._once(event, ("crop", padding, individuals, data_max, plot), make)

    def video(
        self,
        event: DetectionEvent,
        width: int | None,
        crf: int,
        padding: float,
        individuals: tuple[Individual, ...] = (),
        data_max: int | None = None,
        plot: bool = True,
    ) -> bytes:
        key = ("video", width, crf, padding, individuals, plot)
        # The one without a limit does when it happens to be small enough.
        whole = self._of(event).get((*key, None))
        if whole is not None and (data_max is None or len(whole) <= data_max):
            return whole
        return self._once(
            event,
            (*key, data_max),
            lambda: encode_video(
                event.observations,
                width=width,
                crf=crf,
                padding=padding,
                data_max=data_max,
                plot=plot,
                individuals=individuals,
            ),
        )

    def attachments(
        self,
        event: DetectionEvent,
        config: MediaConfig,
        individuals: tuple[Individual, ...],
        *,
        image_max: int | None = None,
        video_max: int | None = None,
    ) -> list[Attachment]:
        timestamp = event.best.date.isoformat(timespec="milliseconds").replace(":", "-")
        padding = config.crop_padding
        pictures = {
            "image": self.original(event, image_max) if config.include_image else None,
            "photo": self.annotated(event, individuals, image_max)
            if config.include_plot
            else None,
            "crop": self.crop(event, padding, individuals, image_max)
            if config.include_crop
            else None,
        }
        attachments = [
            Attachment(name, f"{timestamp}_{name}.jpg", content, "image/jpeg")
            for name, content in pictures.items()
            if content is not None
        ]
        if config.include_video:
            video = self.video(
                event,
                config.video_width,
                config.video_crf,
                padding,
                individuals,
                video_max,
            )
            attachments.append(
                Attachment("video", f"{timestamp}.mp4", video, "video/mp4")
            )
        return attachments
