"""What the detectors see now, for the application to show."""

import base64
from collections.abc import Callable, Collection, Hashable
from functools import partial
from time import monotonic

import cv2
import numpy as np

from aidetector.adapters.media.images import encode_jpeg
from aidetector.adapters.sources.streams import CapturedFrame, next_moment
from aidetector.application.ports import TrackIdentities
from aidetector.contract.messages import (
    LiveBox,
    LiveCameras,
    LiveCandidate,
    LiveFrame,
    LiveIdentity,
    LiveImage,
    LivePicture,
)
from aidetector.contract.shape import Shape
from aidetector.domain.models import BoundingBox, Individual, Observation, Pixels

# A watched camera's pictures, as the application shows them from its own
# connection to a camera: about eight a second, 960 pixels wide.
PICTURE_INTERVAL = 1 / 8
PICTURE_WIDTH = 960
PICTURE_QUALITY = 80
# Pixels an outline may stray from the segmentation's, to draw it with fewer points.
OUTLINE_TOLERANCE = 2.0

SendNewest = Callable[[Hashable, Callable[[], Shape]], None]


def _picture(camera: str, image: Pixels) -> LivePicture:
    jpeg = encode_jpeg(image, quality=PICTURE_QUALITY)
    return LivePicture(camera=camera, jpeg=base64.b64encode(jpeg).decode())


def _identity(individual: Individual | None) -> LiveIdentity | None:
    if individual is None:
        return None
    return LiveIdentity(
        kind=individual.kind,
        sighting=individual.sighting,
        name=individual.name,
        candidates=[
            LiveCandidate(name=candidate.name, score=round(candidate.score, 3))
            for candidate in individual.candidates
        ],
    )


def _outline(points: tuple[tuple[int, int], ...]) -> list[tuple[int, int]]:
    if not points:
        return []
    simple = cv2.approxPolyDP(
        np.asarray(points, np.int32), OUTLINE_TOLERANCE, closed=True
    )
    return [(x, y) for x, y in simple.reshape(-1, 2).tolist()]


class LiveView:
    """Sends the pictures and boxes that someone looks at, made when their
    turn comes, and nothing else.

    The pictures are those of the connection that detection has already: some
    cameras allow no second one, and each decodes the whole stream again.
    """

    def __init__(self, send: SendNewest):
        self._send = send
        self._pictures: frozenset[str] = frozenset()
        self._frames: frozenset[str] = frozenset()
        # When the next is due; each key is only used by the thread of its
        # camera or its detector.
        self._next: dict[Hashable, float] = {}

    def give(self, cameras: Collection[str]) -> None:
        """Detection reads these cameras from now on, so they are shown from here."""
        self._send("cameras", lambda: LiveCameras(cameras=sorted(cameras)))

    def watch(self, pictures: Collection[str], frames: Collection[str]) -> None:
        """Someone looks at the pictures of the first cameras from now on, and
        at what is found on the second."""
        self._pictures = frozenset(pictures)
        self._frames = frozenset(frames)

    def wants(self, camera: str, sampled_at: float) -> bool:
        return camera in self._pictures and sampled_at >= self._next.get(camera, 0.0)

    def show(self, camera: str, frame: CapturedFrame, sampled_at: float) -> None:
        if not self.wants(camera, sampled_at):
            return
        self._next[camera] = next_moment(sampled_at, PICTURE_INTERVAL)
        # Shrunk here and only once, when a detector keeps the same width.
        image = frame.at_width(PICTURE_WIDTH).image
        self._send(camera, partial(_picture, camera, image))

    def observer(
        self, detector: str, interval: float, identities: TrackIdentities | None = None
    ) -> Callable[[str, Observation], None]:
        """What shows this detector's observations. With identities, tracked
        boxes carry who they are at the moment they are sent."""
        # A few pictures may be missed, and one may take a while.
        valid_for = max(15.0, 3 * interval + 5)

        def found(
            camera: str, width: int, height: int, boxes: tuple[BoundingBox, ...]
        ) -> LiveFrame:
            return LiveFrame(
                camera=camera,
                detector=detector,
                valid_for=valid_for,
                image=LiveImage(width=width, height=height),
                boxes=[
                    LiveBox(
                        x1=box.x1,
                        y1=box.y1,
                        x2=box.x2,
                        y2=box.y2,
                        label=box.label,
                        confidence=box.confidence,
                        track_id=box.track_id,
                        outline=_outline(box.outline),
                        identity=_identity(
                            None
                            if identities is None or box.track_id is None
                            else identities.identity(camera, box.track_id)
                        ),
                    )
                    for box in boxes
                ],
            )

        def show(camera: str, observation: Observation) -> None:
            key = (camera, detector)
            now = monotonic()
            if camera in self._frames and now >= self._next.get(key, 0.0):
                self._next[key] = next_moment(now, PICTURE_INTERVAL)
                assert observation.image is not None
                height, width = observation.image.shape[:2]
                # Do not pin the full BGR frame in the pipe queue while waiting to send.
                self._send(
                    key, partial(found, camera, width, height, observation.boxes)
                )

        return show
