"""Validate external configuration without loading files or inspecting hardware."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import (
    AfterValidator,
    AnyHttpUrl,
    AnyUrl,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    UrlConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

Probability = Annotated[float, Field(ge=0, le=1)]
Duration = Annotated[float, Field(ge=0)]
PositiveDuration = Annotated[float, Field(gt=0)]
PaddingRatio = Annotated[float, Field(ge=0)]
PositiveInt = Annotated[int, Field(gt=0)]
NonEmptyString = Annotated[str, Field(min_length=1, pattern=r"\S")]
ClockTime = Annotated[str, Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")]
SourceList = Annotated[
    list[NonEmptyString], Field(min_length=1, json_schema_extra={"uniqueItems": True})
]
ProbabilityMap = Annotated[dict[NonEmptyString, Probability], Field(min_length=1)]
DurationMap = Annotated[dict[NonEmptyString, Duration], Field(min_length=1)]
PositiveDurationMap = Annotated[
    dict[NonEmptyString, PositiveDuration], Field(min_length=1)
]
PositiveIntMap = Annotated[dict[NonEmptyString, PositiveInt], Field(min_length=1)]
TrackingMap = Annotated[dict[NonEmptyString, bool], Field(min_length=1)]
# Two numbers, written so that the schema gives both coordinates a type.
Point = Annotated[tuple[Probability, ...], Field(min_length=2, max_length=2)]
Area = Annotated[
    tuple[Point, ...],
    Field(
        min_length=3,
        description="Polygon corners as x, y fractions of the picture's width and height.",
    ),
]
HttpMethod = Literal["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"]
_HTTP_URL = TypeAdapter(AnyHttpUrl)
_SOURCE_URL = TypeAdapter(
    Annotated[
        AnyUrl,
        UrlConstraints(
            allowed_schemes=["rtsp", "rtsps", "http", "https", "tcp", "udp"],
            host_required=True,
        ),
    ]
)


SourceKind = Literal["image", "video", "stream"]
_MEDIA_KINDS: dict[str, SourceKind] = {
    **dict.fromkeys(
        (".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"), "image"
    ),
    **dict.fromkeys(
        (
            ".avi",
            ".m4v",
            ".mkv",
            ".mov",
            ".mp4",
            ".mpeg",
            ".mpg",
            ".mts",
            ".ts",
            ".webm",
            ".wmv",
        ),
        "video",
    ),
}


def source_kind(source: str) -> SourceKind:
    """Classify supported source syntax without opening files or network connections."""
    if source.isdecimal():
        return "stream"
    if "://" not in source:
        kind = _MEDIA_KINDS.get(Path(source).suffix.lower())
        if kind is None:
            raise ValueError(
                "Use an image/video path, camera index, or supported stream URL"
            )
        return kind
    try:
        url = _SOURCE_URL.validate_python(source, strict=True)
    except ValidationError:
        raise ValueError(
            "Source URL is invalid; use RTSP, HTTP(S), TCP, or UDP with a valid host and port"
        ) from None
    if url.scheme not in {"http", "https"}:
        return "stream"
    kind = _MEDIA_KINDS.get(Path(url.path or "").suffix.lower(), "stream")
    if kind == "image":
        raise ValueError("HTTP image sources are not supported; use a local image file")
    return kind


def _http_url(value: str, problem: str) -> str:
    try:
        _HTTP_URL.validate_python(value, strict=True)
    except ValidationError:
        raise ValueError(problem) from None
    return value


def _sequence(value: object) -> object:
    if value is None:
        return []
    if isinstance(value, (str, dict)):
        return [value]
    return value


class _ConfigModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, allow_inf_nan=False, validate_default=True
    )


_PER_CLASS = (
    "One value, or a value per class; a class left out has the default. Classes "
    "with different values make events of their own."
)


class YoloConfig(_ConfigModel):
    model: NonEmptyString
    task: Literal["detect", "segment"] = "detect"
    confidence: Probability | ProbabilityMap = 0
    tracking: bool | TrackingMap = Field(
        default=False,
        description="Follow every class, or say per class: a class set to true "
        "is followed for the live view and identities and starts no events, and "
        "the other classes start events without being followed.",
    )
    time_max: PositiveDuration | PositiveDurationMap = Field(
        default=60, description=_PER_CLASS
    )
    timeout: Duration | DurationMap = Field(default=5, description=_PER_CLASS)
    cooldown: Duration | DurationMap = 0
    include_trailing_time: Duration = 1
    frames_min: PositiveInt | PositiveIntMap = Field(default=3, description=_PER_CLASS)
    imgsz: PositiveInt = 640

    @model_validator(mode="after")
    def followed_classes(self) -> YoloConfig:
        if isinstance(self.tracking, dict):
            if not self.followed:
                raise ValueError("A tracking map must follow at least one class")
            if isinstance(self.confidence, dict) and not self.followed <= set(
                self.confidence
            ):
                raise ValueError(
                    "A followed class must be selected by the confidence map"
                )
        return self

    @property
    def followed(self) -> frozenset[str]:
        """The classes a tracking map follows, which start no events."""
        if isinstance(self.tracking, dict):
            return frozenset(name for name, follow in self.tracking.items() if follow)
        return frozenset()

    @property
    def outlines_tracks(self) -> bool:
        """Follows objects and outlines them, as recognising individuals needs."""
        return bool(self.tracking) and self.task == "segment"


class SourceConfig(_ConfigModel):
    source: Annotated[tuple[NonEmptyString, ...], Field(min_length=1, repr=False)]
    interval: Duration = 0
    frame_retention: PositiveInt = 15
    frames_width: Annotated[int, Field(ge=2)] = 1280
    areas: dict[NonEmptyString, Area] = Field(
        default_factory=dict,
        repr=False,
        description="Per source, the area a detection's box centre must lie in to count.",
    )

    @field_validator(
        "source", mode="before", json_schema_input_type=NonEmptyString | SourceList
    )
    @classmethod
    def normalize_sources(cls, value: object) -> object:
        return _sequence(value)

    @field_validator("source")
    @classmethod
    def validate_sources(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        sources = tuple(source.strip() for source in value)
        if len(set(sources)) != len(sources):
            raise ValueError("Sources must be unique within a detector")
        kinds = {source_kind(source) for source in sources}
        if "stream" in kinds and len(kinds) > 1:
            raise ValueError(
                "Put finite files and live streams in separate detector definitions"
            )
        return sources

    @model_validator(mode="after")
    def areas_of_sources(self) -> SourceConfig:
        if not set(self.areas) <= set(self.source):
            raise ValueError("An area must belong to one of the detector's sources")
        return self


class VLMConfig(_ConfigModel):
    model_config = ConfigDict(
        json_schema_extra={
            "if": {
                "properties": {"key": {"type": "string"}},
                "required": ["key"],
            },
            "then": {
                "required": ["model"],
                "properties": {
                    "model": {
                        "anyOf": [
                            {"type": "string", "minLength": 1},
                            {"type": "array", "minItems": 1},
                        ]
                    }
                },
            },
        }
    )

    prompt: NonEmptyString
    model: tuple[NonEmptyString, ...] = ()
    key: str | None = Field(default=None, repr=False)
    url: str | None = Field(default=None, repr=False)
    headers: dict[str, str] = Field(default_factory=dict, repr=False)
    strategy: Literal["IMAGE", "VIDEO"] = "VIDEO"
    crop_padding: PaddingRatio = 0.1
    timeout: PositiveDuration = 30
    attempts: PositiveInt = 3

    @field_validator(
        "model",
        mode="before",
        json_schema_input_type=NonEmptyString | list[NonEmptyString],
    )
    @classmethod
    def normalize_models(cls, value: object) -> object:
        return _sequence(value)

    @model_validator(mode="after")
    def connected_model(self) -> VLMConfig:
        if self.key is not None and not self.model:
            raise ValueError("Connected verification requires a model")
        return self


class ExporterConfig(_ConfigModel):
    confidence: Probability | ProbabilityMap | None = None
    crop_padding: PaddingRatio = 0.1
    export_rejected: bool = False


class HttpConfig(_ConfigModel):
    url: NonEmptyString = Field(repr=False)
    method: HttpMethod = "GET"
    timeout: PositiveDuration = 30
    headers: dict[str, str] | None = Field(default=None, repr=False)
    body: str | None = Field(default=None, repr=False)

    @field_validator("url")
    @classmethod
    def http_url(cls, value: str) -> str:
        return _http_url(value, "HTTP destination URL is invalid")


class MediaConfig(ExporterConfig):
    include_image: bool = False
    include_plot: bool = False
    include_crop: bool = False
    include_video: bool = False
    video_width: Annotated[int, Field(ge=2)] | None = 1280
    video_crf: Annotated[int, Field(ge=0, le=51)] = 28


class QuietHours(_ConfigModel):
    """A daily period, in this computer's local time; it may run past midnight."""

    start: ClockTime
    end: ClockTime


class TelegramConfig(MediaConfig):
    token: NonEmptyString = Field(repr=False)
    chat: NonEmptyString
    alert_every: PositiveInt = 1
    quiet: QuietHours | None = Field(
        default=None, description="Alerts in this period arrive without sound."
    )
    include_video: bool = True
    timeout: PositiveDuration = 30


class WebhookConfig(MediaConfig, HttpConfig):
    method: HttpMethod = "POST"
    token: str | None = Field(default=None, repr=False)
    data_type: Literal["binary", "base64", "none", "file"] = Field(
        default="binary",
        description=(
            "binary: form fields and files; base64: JSON; none: no content; file: the "
            "first chosen picture or video as the whole body, or `body` without one."
        ),
    )
    data_max: PositiveInt | None = None
    include_crop: bool = True


class DiskConfig(ExporterConfig):
    directory: str | None = Field(
        default=None,
        pattern=r"^[^/\\:]*[^./\\:\s][^/\\:]*$",
        description="Single category directory name under detections/.",
    )
    strategy: Literal["ALL", "BEST"] = "BEST"
    export_rejected: bool = True


class ExportersConfig(_ConfigModel):
    disk: tuple[DiskConfig, ...] = ()
    telegram: tuple[TelegramConfig, ...] = ()
    webhook: tuple[WebhookConfig, ...] = ()

    @field_validator(
        "disk",
        mode="before",
        json_schema_input_type=DiskConfig | list[DiskConfig] | None,
    )
    @classmethod
    def normalize_disk(cls, value: object) -> object:
        return _sequence(value)

    @field_validator(
        "telegram",
        mode="before",
        json_schema_input_type=TelegramConfig | list[TelegramConfig] | None,
    )
    @classmethod
    def normalize_telegram(cls, value: object) -> object:
        return _sequence(value)

    @field_validator(
        "webhook",
        mode="before",
        json_schema_input_type=WebhookConfig | list[WebhookConfig] | None,
    )
    @classmethod
    def normalize_webhook(cls, value: object) -> object:
        return _sequence(value)


class HealthcheckConfig(HttpConfig):
    interval: PositiveDuration = 60
    timeout: PositiveDuration = 5


def _suffix(value: str) -> str:
    url = urlsplit(value)
    path = url.path if url.scheme in {"http", "https"} else value
    return Path(path).suffix.lower()


def _onnx_file(value: str) -> str:
    if _suffix(value) != ".onnx":
        raise ValueError("The model must be an ONNX file")
    return value


def _checkpoint_file(value: str) -> str:
    if _suffix(value) != ".pt":
        raise ValueError("The model must be a .pt checkpoint")
    return value


OnnxFile = Annotated[NonEmptyString, AfterValidator(_onnx_file)]
CheckpointFile = Annotated[NonEmptyString, AfterValidator(_checkpoint_file)]


class DinoConfig(_ConfigModel):
    """Check an event's boxes locally with an image model, before any VLM.

    A model trained on the detector's classes judges the boxes by itself. Any
    model's embeddings compare them with previous manual reviews from the same
    camera and recordings folder.
    """

    model: OnnxFile
    size: PositiveInt = 224
    mode: Literal["observe", "filter"] = "observe"
    confidence: Probability | ProbabilityMap = Field(
        default=0.5,
        description="The model's score from which a box counts as real, for "
        "every class it shares with the detector or per class. A class left "
        "out of a map is not judged.",
    )
    examples_min: Annotated[int, Field(ge=1, le=32)] = 3
    similarity_min: Probability = 0.85
    margin_min: Probability = 0.05


class DetectorConfig(_ConfigModel):
    detection: SourceConfig
    yolo: YoloConfig | None = None
    dino: DinoConfig | None = None
    vlm: tuple[VLMConfig, ...] = ()
    exporters: ExportersConfig = Field(default_factory=ExportersConfig)

    @model_validator(mode="after")
    def dino_needs_boxes(self) -> DetectorConfig:
        if self.dino is not None and self.yolo is None:
            raise ValueError("DINO event checks need YOLO detection boxes")
        return self

    @property
    def active_vlm(self) -> tuple[VLMConfig, ...]:
        return tuple(verifier for verifier in self.vlm if verifier.key is not None)

    @field_validator(
        "vlm", mode="before", json_schema_input_type=VLMConfig | list[VLMConfig] | None
    )
    @classmethod
    def normalize_vlm(cls, value: object) -> object:
        return _sequence(value)

    @field_validator(
        "exporters", mode="before", json_schema_input_type=ExportersConfig | None
    )
    @classmethod
    def normalize_exporters(cls, value: object) -> object:
        return {} if value is None else value


class ReaderConfig(_ConfigModel):
    """Read the name an individual carries on itself in characters, such as
    the number on the tag it wears, which is then its name."""

    finder: CheckpointFile = Field(
        description="Text detector of Ultralytics that finds the words in a "
        "camera's picture, such as yolo26m-text.pt, as a path or an http(s) URL "
        "ending in .pt."
    )
    reader: OnnxFile = Field(
        description="Recognition model of PP-OCR that reads a word, such as "
        "PP-OCRv6_medium_rec.onnx, as a path or an http(s) URL ending in .onnx."
    )
    size: PositiveInt = Field(
        description="Pixels of its longer side at which a picture is shown to "
        "the finder."
    )
    pattern: NonEmptyString | None = Field(
        default=None,
        description="Regular expression that the whole of a read has to match "
        "to count; its first group, when it has one, is the name, so "
        "(\\d{4})\\d? takes four digits and leaves out a check digit after "
        "them. Every read counts unless given.",
    )
    interval: Duration = Field(
        description="Seconds between two looks at a camera's picture."
    )
    height_min: PositiveInt = Field(
        description="Pixels high the characters of a word have to stand in the "
        "picture; smaller ones read as noise."
    )
    reach: Annotated[float, Field(ge=0)] = Field(
        description="How far outside an individual's outline a word may be "
        "and still hang on it, in heights of the word: a tag hangs from an ear, "
        "and an outline may leave it out. Every other individual's outline has "
        "to be more than this further from the word."
    )
    finder_confidence: Probability = Field(
        description="How sure the finder must be of a word."
    )
    confidence: Probability = Field(
        description="How sure the reader must be of the character of a name it "
        "is least sure of, for the read to count."
    )
    reads_min: PositiveInt = Field(
        description="Pictures a name must be read on so, to be the individual's name."
    )
    kept_max: PositiveInt = Field(
        description="The tallest words read on a track that are kept as "
        "pictures, to train a reader with."
    )
    cameras: tuple[NonEmptyString, ...] | None = Field(
        default=None,
        repr=False,
        description="The camera sources whose pictures this reader reads, of "
        "those a detector follows the individuals on; all of them unless "
        "given. With an empty list it reads none and its models are not opened.",
    )

    def reads(self, source: str) -> bool:
        """Whether it reads the pictures of this camera source."""
        return self.cameras is None or source in self.cameras

    @field_validator("pattern")
    @classmethod
    def regular_expression(cls, value: str | None) -> str | None:
        if value is not None:
            try:
                re.compile(value)
            except re.error as error:
                raise ValueError(f"is not a regular expression: {error}") from error
        return value


# A reader's name says who gave a name, and its files in a sighting start
# with it.
ReaderName = Annotated[str, Field(pattern=r"^[a-z][a-z0-9-]*$")]


class DepartureConfig(_ConfigModel):
    """When an individual has come out of a place where an identity provider
    says who is, and whether the provider's word is about it."""

    inside_min: PositiveDuration = Field(
        description="Seconds a track must still be followed after its outline "
        "came over the exit before it counts as having come out."
    )
    named_max: PositiveDuration = Field(
        description="Seconds before it came over the exit from which the "
        "provider's word counts."
    )
    appeared_max: Duration = Field(
        description="Seconds after it was first seen within which one whose "
        "box stays over the exit until its outline reaches it counts as first "
        "seen there; an individual that steps out is often first seen just "
        "beside it or momentarily split by gate bars."
    )
    early_max: Duration = Field(
        description="Seconds one that came out waits for the place to say that "
        "it let it out; the camera may see it leave before the place says so."
    )
    repeat_max: Duration = Field(
        description="Seconds within which another refusal of the same "
        "individual cancels the previous refused track's naming and pictures, "
        "since it never left the place."
    )


class FindingConfig(_ConfigModel):
    """How the point where an individual comes out of a place is found, on a
    camera whose exit for that place is set to `"auto"`: there the individuals
    a place lets out are first seen, time and again, and seldom anyone else."""

    columns: PositiveInt = Field(
        description="The picture is laid out in this many columns of cells; "
        "an individual first seen counts in its cell and the eight around it."
    )
    rows: PositiveInt = Field(description="And in this many rows.")
    before: Duration = Field(
        description="Seconds before the place lets an individual out from "
        "which one first seen may be it; the camera may see it leave before "
        "the place says so."
    )
    after: Duration = Field(
        description="Seconds after the place identifies the next until which "
        "one first seen may be the one it let out."
    )
    waited_max: PositiveDuration = Field(
        description="Seconds after it let one out until which that one may "
        "be first seen, where the place identifies no next one sooner."
    )
    lived_min: Duration = Field(
        description="Seconds a track must be followed to count as an "
        "individual first seen."
    )
    let_out_min: PositiveInt = Field(
        description="How many individuals the place must have let out before "
        "its exit is looked for."
    )
    share_min: Probability = Field(
        description="An exit's cell had an individual first seen in at least "
        "this share of the times the place let one out."
    )
    contrast_min: Annotated[float, Field(gt=0)] = Field(
        description="And individuals are first seen there at least this many "
        "times as often in those times as in the rest of the time."
    )
    recent_min: PositiveInt = Field(
        description="The exit is also looked for among the last individuals "
        "the place let out alone, from this many on: a camera that saw none "
        "of them come out for a night finds it the next day all the same."
    )
    recent_max: PositiveInt = Field(description="And among at most this many of them.")
    found_min: PositiveInt = Field(
        description="How many times in a row, each after the place let "
        "another one out, the exit must be found before it counts."
    )
    moved_max: Probability = Field(
        description="And it lies at most this far from where it was found the "
        "time before, as a fraction of the picture's width and height."
    )


class CamerasConfig(_ConfigModel):
    """How an individual comes by the name it has on another camera of the
    same detector: two cameras that see the same floor see the same
    individuals walk there, step for step."""

    columns: PositiveInt = Field(
        description="Each picture is laid out in this many columns of cells; "
        "an individual stands in the cell under the middle of its box's "
        "lower edge."
    )
    rows: PositiveInt = Field(description="And in this many rows.")
    stepped_min: Annotated[float, Field(gt=0, le=1)] = Field(
        description="How far a track must have gone on to have taken a step, "
        "as a fraction of the picture's width and height."
    )
    apart_max: PositiveDuration = Field(
        description="Seconds apart within which a step on one camera and a "
        "step on the other were taken together."
    )
    otherwise: PositiveDuration = Field(
        description="Seconds apart around which two steps are counted as not "
        "taken together, to compare with: individuals that only walk at the "
        "same times of the day step as often this far apart as together."
    )
    steps_min: PositiveInt = Field(
        description="How many steps must have been taken into a cell before "
        "it can lie on the floor both cameras see."
    )
    share_min: Annotated[float, Field(gt=0, le=1)] = Field(
        description="Fraction of steps into each cell that must coincide "
        "directly with steps into its partner on the other camera."
    )
    contrast_min: Annotated[float, Field(gt=0)] = Field(
        description="Minimum ratio of coincident to delayed steps, including "
        "neighbouring cells on the other camera."
    )
    cells_min: PositiveInt = Field(
        description="Minimum number of distinct matching cells on each camera "
        "before the two can share names."
    )
    together_min: PositiveInt = Field(
        description="A track without a name takes the name of a track on the "
        "other camera once the two have taken this many steps together on "
        "the floor both see, with nobody else of either camera there."
    )

    @model_validator(mode="after")
    def check_grid_and_timing(self) -> CamerasConfig:
        if self.cells_min > self.rows * self.columns:
            raise ValueError("cells_min cannot exceed the number of grid cells")
        if self.otherwise <= 2 * self.apart_max:
            raise ValueError("otherwise must be more than twice apart_max")
        return self


class AgrigateConfig(_ConfigModel):
    """Agrigate's farm service, which reads who is at a place from the farm's
    own systems, such as its milking robots."""

    url: NonEmptyString = Field(
        default="http://localhost:8099",
        repr=False,
        description="Where the farm service answers.",
    )
    token: str | None = Field(
        default=None,
        repr=False,
        description="The farm service's token, when it asks for one.",
    )
    exits: dict[NonEmptyString, dict[NonEmptyString, Point | Literal["auto"]]] = Field(
        default_factory=dict,
        repr=False,
        description="Per camera source, the places watched on that camera and "
        "where an individual comes out of each: a point as x, y fractions of "
        "the picture's width and height, or 'auto' to find that point by itself "
        "(`providers.finding`). Only places listed here are watched on a "
        "camera. The individual first seen with its outline over the exit "
        "point gets the place's name for it.",
    )

    @field_validator("url")
    @classmethod
    def http_url(cls, value: str) -> str:
        return _http_url(value, "The farm service's URL is invalid")


class ProvidersConfig(_ConfigModel):
    """What else says who an individual is, besides its looks: identity
    providers."""

    model_config = ConfigDict(
        json_schema_extra={
            "if": {
                "anyOf": [
                    {"required": [name], "properties": {name: {"type": "object"}}}
                    for name in ("agrigate", "departure", "finding")
                ]
            },
            "then": {
                "required": ["departure", "finding"],
                "properties": {
                    "departure": {"type": "object"},
                    "finding": {"type": "object"},
                },
            },
        }
    )

    agrigate: AgrigateConfig | None = Field(
        default=None,
        description="Name the individuals that leave a place where Agrigate's "
        "farm service says who is.",
    )
    readers: dict[ReaderName, ReaderConfig] = Field(
        default_factory=dict,
        description="Read the name each individual carries on itself, such as "
        "the number on its tag, and name it so; each reader by a name of its "
        "own, such as ear-tag, under which it names.",
    )
    departure: DepartureConfig | None = Field(
        default=None,
        description="When an individual has left a provider's place and gets "
        "the name the provider gave there. Required together with `finding` "
        "when naming individuals at places.",
    )
    finding: FindingConfig | None = Field(
        default=None,
        description="How the point where an individual comes out of a "
        "provider's place is found on a camera whose exit is set to 'auto'. "
        "Required together with `departure` when naming individuals at places.",
    )
    cameras: CamerasConfig | None = Field(
        default=None,
        description="Give an individual the name it has on another camera of "
        "the same detector, where the two see the same floor; which floor "
        "that is, is found by itself.",
    )

    @field_validator("readers")
    @classmethod
    def own_names(cls, value: dict[str, ReaderConfig]) -> dict[str, ReaderConfig]:
        if taken := {"person", "agrigate"} & value.keys():
            raise ValueError(f"A reader cannot be called {min(taken)}")
        return value

    @model_validator(mode="after")
    def place_rules_complete(self) -> ProvidersConfig:
        if (self.departure is None) != (self.finding is None):
            raise ValueError(
                "providers.departure and providers.finding must be set together"
            )
        if self.agrigate is not None and (
            self.departure is None or self.finding is None
        ):
            raise ValueError(
                "providers.agrigate requires providers.departure and providers.finding"
            )
        return self


class VisitConfig(_ConfigModel):
    """Which pictures are taken of an individual while it is followed, after
    it came by a name."""

    time_max: PositiveDuration = Field(
        description="Seconds it is followed after it came by a name."
    )
    interval: Duration = Field(description="Seconds between two pictures.")
    same_min: Probability = Field(
        description="A picture that is less like every picture taken before "
        "it than this, as cosine likeness, is taken to show another "
        "individual, which the tracker went on with: it and those after it "
        "are not kept. The model that recognises says how alike they are, "
        "and without one the pictures' model.",
    )
    area_min: Probability = Field(
        description="Share of the camera's picture that its box has to cover.",
    )
    edge_area_min: Probability = Field(
        description="That share for a box that touches an edge of the camera's "
        "picture; one that touches two is never kept.",
    )
    covered_max: Probability = Field(
        description="Share of its box that may lie inside the outlines of "
        "others on a picture that is kept; one without an outline counts with "
        "its box. A picture with more of it under another is taken and not "
        "kept: it only says whether the track still shows the same individual.",
    )
    lost_max: Duration = Field(
        description="Seconds after a followed track was last seen in which a "
        "new track can go on under its name and with its pictures: a tracker "
        "may give an individual a new number. Only with a model that "
        "recognises; without one a new track is never taken for a lost one.",
    )
    lost_same_min: Probability = Field(
        description="How like one of that track's pictures the new track's "
        "first picture has to be for it, as the model that recognises sees "
        "them, as cosine likeness. It asks more "
        "than `same_min`: a track says by itself that it is still the same "
        "individual, and a new one beside it does not.",
    )
    lost_distance_max: Probability = Field(
        description="How far from where the track was last seen such a new "
        "track may appear, between their boxes' centres, as a share of the "
        "picture's diagonal.",
    )
    end_away: PositiveDuration = Field(
        description="Seconds out of sight after which the following ends."
    )


class PicturesConfig(_ConfigModel):
    """Which pictures are kept of an individual that came by a name, as a
    model sees them that says how alike two pictures are."""

    model: OnnxFile = Field(
        description="ONNX embedding model that says how alike two pictures "
        "are, as a path or an http(s) URL ending in .onnx. It runs on the "
        "processor and need not know the individuals; the numbers below "
        "belong to it.",
    )
    size: PositiveInt | None = Field(
        default=None,
        description="Side, in pixels, of the square pictures the model is "
        "given, for a model that takes pictures of any size.",
    )
    visit: VisitConfig
    alike_max: Probability = Field(
        description="A picture is kept when it is less like every picture kept "
        "under its name than this, as cosine likeness, so the pictures of a "
        "name differ.",
    )


class IndividualsConfig(_ConfigModel):
    """Follow individuals of tracked classes and say who each is, in every detector."""

    model: OnnxFile | None = Field(
        default=None,
        description="ONNX embedding model that recognises individuals, as a path "
        "or an http(s) URL ending in .onnx. Without one, an individual has the "
        "name a person or a provider gave it for as long as it is tracked.",
    )
    labels: Annotated[tuple[NonEmptyString, ...], Field(min_length=1)] = Field(
        description="Detection classes whose tracked objects are individuals."
    )
    precision: Annotated[float, Field(gt=0, le=1)] = Field(
        default=0.99,
        description="Share of names that must be right when the installation sets "
        "its naming threshold from its own named sightings.",
    )
    providers: ProvidersConfig = Field(
        default_factory=ProvidersConfig,
        description="What else says who an individual is: a place that knows "
        "who is there, or the name it carries on itself.",
    )
    pictures: PicturesConfig = Field(
        description="Which pictures are kept of an individual that came by a "
        "name, and the model that says how alike two of them are."
    )

    @field_validator(
        "labels",
        mode="before",
        json_schema_input_type=NonEmptyString | list[NonEmptyString],
    )
    @classmethod
    def normalize_labels(cls, value: object) -> object:
        return _sequence(value)


class OnnxConfig(_ConfigModel):
    provider: NonEmptyString | None = None
    winml: bool = True
    opset: PositiveInt = 20


class Config(_ConfigModel):
    schema_url: str | None = Field(default=None, alias="$schema")
    detectors: Annotated[tuple[DetectorConfig, ...], Field(min_length=1)]
    onnx: OnnxConfig = Field(default_factory=OnnxConfig)
    health: HealthcheckConfig | None = None
    individuals: IndividualsConfig | None = None

    @model_validator(mode="after")
    def tracked_individuals(self) -> Config:
        if self.individuals is not None and not any(
            detector.yolo is not None and detector.yolo.outlines_tracks
            for detector in self.detectors
        ):
            raise ValueError(
                "Recognising individuals needs a detector with object tracking and a "
                'segmentation model: set "tracking": true and "task": "segment"'
            )
        return self


class ConfigurationError(ValueError):
    """User-actionable config error, without credentials or raw input in the message."""


def load_config(path: Path) -> Config:
    try:
        content = path.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise ConfigurationError(f"Configuration not found: {path}") from error
    except OSError as error:
        raise ConfigurationError(f"Cannot read configuration: {path}") from error
    except UnicodeError as error:
        raise ConfigurationError(f"Configuration must use UTF-8: {path}") from error
    try:
        return Config.model_validate_json(content)
    except ValidationError as error:
        details = "\n".join(
            f"  {'.'.join(map(str, item['loc'])) or 'document'}: {item['msg']}"
            for item in error.errors(include_input=False, include_url=False)
        )
        raise ConfigurationError(
            f"Invalid configuration in {path}:\n{details}"
        ) from error
