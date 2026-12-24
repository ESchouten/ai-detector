"""A detector: which cameras it watches, what it looks for in their pictures,
and what becomes of what it finds."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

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
    one_or_more,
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


class VLMConfig(ConfigModel):
    """A question to an AI model about an event, whose answer decides whether
    the event counts."""

    connection: Id | None = Field(
        default=None,
        description="Whom to ask: one of `ai_connections`. Without one the "
        "question waits and nothing is asked.",
    )
    prompt: NonEmptyString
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
    disk: tuple[DiskConfig, ...] = ()
    telegram: tuple[TelegramConfig, ...] = ()
    alarm: bool = Field(
        default=False, description="Ring the phones that listen to the `alarm`."
    )
    webhook: tuple[WebhookConfig, ...] = ()

    @field_validator(
        "disk",
        mode="before",
        json_schema_input_type=DiskConfig | list[DiskConfig] | None,
    )
    @classmethod
    def normalize_disk(cls, value: object) -> object:
        return one_or_more(value)

    @field_validator(
        "telegram",
        mode="before",
        json_schema_input_type=TelegramConfig | list[TelegramConfig] | None,
    )
    @classmethod
    def normalize_telegram(cls, value: object) -> object:
        return one_or_more(value)

    @field_validator(
        "webhook",
        mode="before",
        json_schema_input_type=WebhookConfig | list[WebhookConfig] | None,
    )
    @classmethod
    def normalize_webhook(cls, value: object) -> object:
        return one_or_more(value)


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


class DetectorConfig(ConfigModel):
    name: NonEmptyString | None = None
    preset: PresetConfig | None = None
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
    detection: DetectionConfig = Field(default_factory=DetectionConfig)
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
    def follows_individuals(self) -> bool:
        """Follows what it finds and outlines it, as recognising it needs."""
        return (
            self.yolo is not None
            and bool(self.yolo.tracking)
            and self.yolo.task == "segment"
        )

    @field_validator(
        "vlm", mode="before", json_schema_input_type=VLMConfig | list[VLMConfig] | None
    )
    @classmethod
    def normalize_vlm(cls, value: object) -> object:
        return one_or_more(value)

    @field_validator(
        "exporters", mode="before", json_schema_input_type=ExportersConfig | None
    )
    @classmethod
    def normalize_exporters(cls, value: object) -> object:
        return {} if value is None else value
