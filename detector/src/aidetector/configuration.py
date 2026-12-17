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


class YoloConfig(_ConfigModel):
    model: NonEmptyString
    task: Literal["detect", "segment"] = "detect"
    confidence: Probability | ProbabilityMap = 0
    tracking: bool = False
    fast_tracker: bool = False
    time_max: PositiveDuration | dict[NonEmptyString, PositiveDuration] = 60
    timeout: Duration | DurationMap = 5
    cooldown: Duration | DurationMap = 0
    include_trailing_time: Duration = 1
    frames_min: PositiveInt | dict[NonEmptyString, PositiveInt] = 3
    imgsz: PositiveInt = 640

    @property
    def outlines_tracks(self) -> bool:
        """Follows objects and outlines them, as recognising individuals needs."""
        return self.tracking and self.task == "segment"


class SourceConfig(_ConfigModel):
    source: Annotated[tuple[NonEmptyString, ...], Field(min_length=1, repr=False)]
    interval: Duration = 0
    source_intervals: dict[NonEmptyString, Duration] = Field(
        default_factory=dict,
        repr=False,
        description="Optional per-source sampling interval overrides (seconds).",
    )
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


def _onnx_file(value: str) -> str:
    url = urlsplit(value)
    path = url.path if url.scheme in {"http", "https"} else value
    if Path(path).suffix.lower() != ".onnx":
        raise ValueError("Model must be an ONNX file (.onnx)")
    return value


OnnxFile = Annotated[NonEmptyString, AfterValidator(_onnx_file)]


class ClassifierConfig(_ConfigModel):
    """Optional second-stage ONNX/TensorRT multi-label classifier run on padded crops of Stage-1 YOLO boxes."""

    model: OnnxFile
    confidence: Probability | ProbabilityMap = 0.5
    padding: PaddingRatio = 0.25
    min_box_px: PositiveInt = 24
    interval: Duration = 0
    sources: tuple[NonEmptyString, ...] = Field(default=(), repr=False)

    @field_validator(
        "sources",
        mode="before",
        json_schema_input_type=NonEmptyString | list[NonEmptyString] | None,
    )
    @classmethod
    def normalize_sources(cls, value: object) -> object:
        return _sequence(value)


class YoloVerifierRule(_ConfigModel):
    """Verify completed classifier events on peak frames using a specialist YOLO model."""

    model: NonEmptyString
    classes: tuple[NonEmptyString, ...] = ()
    confirm_classes: tuple[NonEmptyString, ...] = ()
    confidence: Probability | ProbabilityMap = 0.35
    imgsz: PositiveInt = 640
    max_frames: PositiveInt = 5
    min_hits: PositiveInt = 2
    high_confidence: Probability = 0.55
    overlap_padding: PaddingRatio = 0.35
    allow_anywhere: tuple[NonEmptyString, ...] = ()

    @field_validator(
        "classes",
        "confirm_classes",
        "allow_anywhere",
        mode="before",
        json_schema_input_type=NonEmptyString | list[NonEmptyString] | None,
    )
    @classmethod
    def normalize_label_lists(cls, value: object) -> object:
        return _sequence(value)


class FingerprintConfig(_ConfigModel):
    """Prototype cosine-similarity memory learned from farmer thumbs-up/down reviews."""

    enabled: bool = True
    neg_threshold: Probability = 0.88
    pos_threshold: Probability = 0.88
    margin: Probability = 0.04
    same_camera_bonus: Probability = 0.03


class VerifierConfig(_ConfigModel):
    """Local post-event verification combining farmer fingerprint memory and YOLO confirmation."""

    fingerprint: FingerprintConfig = Field(default_factory=FingerprintConfig)
    yolo: tuple[YoloVerifierRule, ...] = ()

    @field_validator(
        "yolo",
        mode="before",
        json_schema_input_type=YoloVerifierRule | list[YoloVerifierRule] | None,
    )
    @classmethod
    def normalize_yolo_rules(cls, value: object) -> object:
        return _sequence(value)


class DetectorConfig(_ConfigModel):
    detection: SourceConfig
    yolo: YoloConfig | None = None
    classifier: tuple[ClassifierConfig, ...] = ()
    verifier: VerifierConfig | None = None
    vlm: tuple[VLMConfig, ...] = ()
    exporters: ExportersConfig = Field(default_factory=ExportersConfig)

    @field_validator(
        "classifier",
        mode="before",
        json_schema_input_type=ClassifierConfig | list[ClassifierConfig] | None,
    )
    @classmethod
    def normalize_classifier(cls, value: object) -> object:
        return _sequence(value)

    @model_validator(mode="after")
    def classifier_needs_yolo(self) -> DetectorConfig:
        if self.classifier and self.yolo is None:
            raise ValueError("A two-stage classifier requires a yolo detector")
        for clf in self.classifier:
            if clf.sources and not set(clf.sources) <= set(self.detection.source):
                raise ValueError(
                    "Classifier sources must belong to the detector's sources"
                )
        if (
            self.classifier
            and self.yolo is not None
            and self.yolo.tracking
            and "fast_tracker" not in self.yolo.model_fields_set
        ):
            return self.model_copy(
                update={"yolo": self.yolo.model_copy(update={"fast_tracker": True})}
            )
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

    finder: OnnxFile = Field(
        description="ONNX model that finds, in a picture of an individual, what "
        "carries its name, such as a tag, as a path or an http(s) URL ending "
        "in .onnx."
    )
    lines: OnnxFile | None = Field(
        default=None,
        description="ONNX model that finds the lines of text on what was found, "
        "as a path or an http(s) URL ending in .onnx. Without it, what was found "
        "is a yellow tag, as cows wear: it is straightened on its yellow and read "
        "the four ways up, on four strips of it, since the large digits sit "
        "lowest; in an infrared picture, without colour, the finds are the light "
        "patches a tag gives. Then, with `herd`, a read the reader is not sure "
        "of is the animal whose number fits its characters best, when that is "
        "at least ten in a hundred and thirty times likelier than the next.",
    )
    reader: OnnxFile = Field(
        description="ONNX model that reads a line of text, as a path or an "
        "http(s) URL ending in .onnx."
    )
    characters: NonEmptyString | None = Field(
        default=None,
        description="The characters the reader may read, such as 0123456789, "
        "of those its model knows; all of them unless given.",
    )
    pattern: NonEmptyString | None = Field(
        default=None,
        description="Regular expression that the whole of a read has to match "
        "to count; its first group, when it has one, is the name, so "
        "(\\d{4})\\d? takes four digits and leaves out a check digit after "
        "them. Every read counts unless given.",
    )
    interval: Duration = Field(
        description="Seconds between two looks at a track's picture."
    )
    height_min: PositiveInt = Field(
        description="Pixels high what the finder found has to be; smaller "
        "characters read as noise."
    )
    finder_confidence: Probability = Field(
        description="How sure the finder must be of what it found."
    )
    lines_confidence: Probability = Field(
        description="How sure the lines model must be of a line of text."
    )
    margin: Probability = Field(
        description="Share of its size kept around an individual's box and "
        "around what the finder found, so what sticks out of a box, such as an "
        "ear, and what hangs tilted are whole."
    )
    line_margin: Probability = Field(
        description="Share of its size kept around a line of text."
    )
    confidence: Probability = Field(
        description="How sure the reader must be of the character of a name it "
        "is least sure of, for the read to count."
    )
    reads_min: PositiveInt = Field(
        description="Pictures a name must be read on so, to be the individual's "
        "name. Reading yellow tags with `herd`, two are enough when the reader "
        "was sure of one of them by itself, and one when the digits it is sure "
        "of fit only one animal."
    )
    kept_max: PositiveInt = Field(
        description="The tallest finds of a track that are kept as pictures, to "
        "train a reader with."
    )
    herd: bool = Field(
        default=False,
        description="Count only a read that is the number of one animal of the "
        "herd Agrigate's farm service knows, and name her by her number there, "
        "the number its places name her by, so that a reader and a place never "
        "give one individual two names. A read is an animal's when it is her "
        "work number, or the end of her life number without its last "
        "character, the check digit, such as the four digits on a Dutch ear "
        "tag. A read that is no animal's, or more than one's, does not count. "
        "Requires `agrigate`.",
    )
    whole_picture: bool = Field(
        default=False,
        description="Look for what carries a name in the whole picture, every "
        "`interval` seconds per camera, rather than in each individual's, and "
        "give a find to the one individual it hangs on; a find on two, or "
        "within another's box, is nobody's. The finder then sees the whole "
        "camera picture, so the detector keeps it at the camera's own width "
        "(`frames_width`) for the reader to see the characters sharp.",
    )
    cameras: list[NonEmptyString] | None = Field(
        default=None,
        description="The camera sources this reader reads on, of those whose "
        "detector follows the individuals; all of them unless given. An empty "
        "list reads on none, so the reader is off.",
    )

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

    @field_validator("readers")
    @classmethod
    def own_names(cls, value: dict[str, ReaderConfig]) -> dict[str, ReaderConfig]:
        if taken := {"person", "agrigate"} & value.keys():
            raise ValueError(f"A reader cannot be called {min(taken)}")
        return value

    @model_validator(mode="after")
    def herd_from_agrigate(self) -> ProvidersConfig:
        if self.agrigate is None and any(
            reader.herd for reader in self.readers.values()
        ):
            raise ValueError("A reader that reads the herd's numbers needs agrigate")
        return self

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
