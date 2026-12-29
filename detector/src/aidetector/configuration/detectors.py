"""A detector: which cameras it watches, what it looks for in their pictures,
and what becomes of what it finds."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, JsonValue, field_validator, model_validator

from aidetector.configuration.common import (
    ONLY_IDS,
    Area,
    ConfigModel,
    Duration,
    DurationMap,
    HttpConfig,
    HttpMethod,
    Id,
    NonEmptyString,
    OnnxFile,
    PaddingRatio,
    PositiveDuration,
    PositiveDurationMap,
    PositiveInt,
    PositiveIntMap,
    PresetConfig,
    Probability,
    ProbabilityMap,
    TrackingMap,
    or_one,
)


class WatchedConfig(ConfigModel):
    """How a detector watches one of its cameras."""

    area: Area | None = Field(
        default=None,
        repr=False,
        description="The part of the picture that a detection's box centre must "
        "lie in to count.",
    )


class DetectionConfig(ConfigModel):
    interval: Duration = 0
    frame_retention: PositiveInt = 15
    frames_width: Annotated[int, Field(ge=2)] = 1280


_PER_CLASS = (
    "One value, or a value per class; a class left out has the default. Classes "
    "with different values make events of their own."
)


class IndividualCooldownConfig(ConfigModel):
    """How long nobody is alerted again of a step of an individual whose name is
    known. Its recordings go on."""

    seconds: PositiveDuration = 86400
    steps: tuple[tuple[NonEmptyString, ...], ...] = Field(
        description="The classes that say the same of an individual, step by step, "
        "such as a water bag and the legs of a calf. A class in no step alerts as "
        "it does for one that has no name.",
    )


class ContainsConfig(ConfigModel):
    """What another model must find inside a box for the box to count, such as the
    two animals of a mounting. It only looks at a picture that has a box."""

    model: NonEmptyString = Field(
        description="A segmentation model: what it finds is measured by its outline.",
    )
    confidence: Probability | ProbabilityMap = Field(
        description="As of `yolo`: a map selects only those classes.",
    )
    count_min: PositiveInt = Field(description="How many it must find in a box.")
    share_min: Probability = Field(
        description="The share of the box that each of them must fill at least.",
    )
    imgsz: PositiveInt = 640

    @property
    def task(self) -> str:
        return "segment"

    @property
    def tracking(self) -> bool:
        return False


class YoloConfig(ConfigModel):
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
    individual_cooldown: IndividualCooldownConfig | None = None
    include_trailing_time: Duration = 1
    frames_min: PositiveInt | PositiveIntMap = Field(default=3, description=_PER_CLASS)
    frames_interval: Duration | DurationMap = Field(
        default=0,
        description="Seconds between the pictures that an event is made of, for "
        "what goes on for long; with 0, all of them. " + _PER_CLASS,
    )
    imgsz: PositiveInt = 640
    contains: ContainsConfig | None = None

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


class VLMConfig(ConfigModel):
    """A question to an AI model about an event, whose answer decides whether
    the event counts."""

    connection: Id | None = Field(
        default=None,
        description="Whom to ask: one of `ai_connections`. Without one the "
        "question waits and nothing is asked.",
    )
    prompt: NonEmptyString
    classes: tuple[NonEmptyString, ...] = Field(
        default=(),
        description="Asked only about an event with one of these classes, instead "
        "of the questions that name none.",
    )
    strategy: Literal["IMAGE", "VIDEO"] = "VIDEO"
    crop_padding: PaddingRatio = 0.1
    timeout: PositiveDuration = 30
    attempts: PositiveInt = 3


class ExporterConfig(ConfigModel):
    confidence: Probability | ProbabilityMap | None = None
    crop_padding: PaddingRatio = 0.1
    export_rejected: bool = False


class MediaConfig(ExporterConfig):
    include_image: bool = False
    include_plot: bool = False
    include_crop: bool = False
    include_video: bool = False
    video_width: Annotated[int, Field(ge=2)] | None = 1280
    video_crf: Annotated[int, Field(ge=0, le=51)] = 28


class TelegramConfig(MediaConfig):
    recipient: Id = Field(description="Whom to alert: one of `recipients`.")
    alert_every: PositiveInt = 1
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


class ExportersConfig(ConfigModel):
    disk: Annotated[tuple[DiskConfig, ...], or_one(DiskConfig)] = ()
    telegram: Annotated[tuple[TelegramConfig, ...], or_one(TelegramConfig)] = ()
    alarm: bool = Field(
        default=False, description="Ring the phones that listen to the `alarm`."
    )
    app: bool = Field(default=False, description="Alert the phones that have the app.")
    webhook: Annotated[tuple[WebhookConfig, ...], or_one(WebhookConfig)] = ()


class DinoConfig(ConfigModel):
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


class DetectorPresetConfig(PresetConfig):
    original: dict[str, JsonValue] = Field(
        default_factory=dict,
        description="What the preset gave for each detection setting that was "
        "changed since, or null where it gave nothing. The server notes it and "
        "leaves those settings as they are when the preset changes.",
    )
    telegram: dict[str, JsonValue] = Field(
        default_factory=dict,
        description="What the preset gave for Telegram alerts. The server notes "
        "it to tell what was changed in an alert since.",
    )


class DetectorConfig(ConfigModel):
    name: NonEmptyString | None = None
    preset: DetectorPresetConfig | None = None
    kind: Id | None = Field(
        default=None,
        description="The kind of individual it is about, such as cow. Its "
        "recordings and webhooks say so.",
    )
    facts: tuple[NonEmptyString, ...] = Field(
        default=(),
        description="What a message on Telegram tells of an individual, and of "
        "each that a doubtful one resembles, in this order: IDs of the connected "
        "system, such as inseminated. What that system does not know is left out.",
    )
    cameras: dict[Id, WatchedConfig] = Field(
        min_length=1,
        description="The cameras it watches, by their IDs.",
        json_schema_extra=ONLY_IDS,
    )
    classes_off: tuple[NonEmptyString, ...] = Field(
        default=(),
        description="Classes of its model that it does not look for. What a preset "
        "has here is only how a detector begins: a person chooses.",
    )
    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    yolo: YoloConfig | None = None
    dino: DinoConfig | None = None
    vlm: Annotated[tuple[VLMConfig, ...], or_one(VLMConfig)] = ()
    exporters: ExportersConfig = Field(default_factory=ExportersConfig)

    @model_validator(mode="after")
    def dino_needs_boxes(self) -> DetectorConfig:
        if self.dino is not None and self.yolo is None:
            raise ValueError("DINO event checks need YOLO detection boxes")
        return self

    @property
    def follows_individuals(self) -> bool:
        """Follows what it finds and outlines it, as recognising it needs."""
        return (
            self.yolo is not None
            and bool(self.yolo.tracking)
            and self.yolo.task == "segment"
        )

    @field_validator(
        "exporters", mode="before", json_schema_input_type=ExportersConfig | None
    )
    @classmethod
    def normalize_exporters(cls, value: object) -> object:
        return {} if value is None else value
