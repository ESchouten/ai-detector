"""The live folder: what a running detector sees now, for whoever looks.

```text
live/
├── session.json                         written by the running detector
├── leases/<source key>.json             written by the web application while someone looks at a camera
├── frames/<source key>.<detector>.json  written by the detector for such a camera: what is in its newest picture
└── pictures/<source key>.jpg            and that picture, of a camera the detector reads itself
```
"""

from typing import Literal

from pydantic import AwareDatetime, Field

from aidetector.contract.shape import LiveShape, SightingId, SourceKey


class LiveSession(LiveShape):
    """session.json: the running detector, which writes it every second."""

    version: Literal[1] = 1
    run_id: str
    updated_at: AwareDatetime
    pictures: list[SourceKey] = []
    """The cameras whose pictures the detector shows: those it reads itself."""


class LiveLease(LiveShape):
    """leases/<source key>.json: until when someone looks at a camera. Only the
    web application writes it."""

    version: Literal[1] = 1
    expires_at: float
    """In seconds since 1970."""


class LiveCandidate(LiveShape):
    name: str
    score: float


class LiveIdentity(LiveShape):
    """Who a tracked box is, once its pictures were saved as a sighting."""

    sighting: SightingId
    name: str | None
    """Set when it is recognised, or was given a name: by a person, an
    identity provider or a reader of the name it carries."""
    candidates: list[LiveCandidate]
    """The named individuals it resembles most, best first."""


class LiveBox(LiveShape):
    """Something the detector found, in pixels of the picture."""

    x1: int
    y1: int
    x2: int
    y2: int
    label: str | None
    confidence: float | None
    track_id: int | None
    outline: list[tuple[int, int]]
    """Points around it, when the model segments and it is followed."""
    identity: LiveIdentity | None


class LiveImage(LiveShape):
    width: int = Field(ge=1)
    height: int = Field(ge=1)


class LiveFrame(LiveShape):
    """frames/<source key>.<detector>.json: what one detector found in one
    picture of a camera."""

    version: Literal[1] = 1
    run_id: str
    source_key: SourceKey
    rule_id: str
    published_at: AwareDatetime
    image: LiveImage
    boxes: list[LiveBox]
