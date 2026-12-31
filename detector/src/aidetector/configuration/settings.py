"""config.json: the cameras, the detectors that watch them, and what they share."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, ValidationError, field_validator, model_validator

from aidetector.configuration.common import (
    ONLY_IDS,
    ConfigModel,
    Id,
    NonEmptyString,
    Point,
    PositiveInt,
    ReaderName,
    source_kind,
)
from aidetector.configuration.detectors import DetectorConfig, VLMConfig
from aidetector.configuration.individuals import IndividualsConfig
from aidetector.configuration.services import (
    AiConnectionConfig,
    AlarmConfig,
    HealthcheckConfig,
    Provider,
    ProvidersConfig,
    RecipientConfig,
)


class OnvifConfig(ConfigModel):
    """Where a camera answers ONVIF, the language most cameras tell their
    stream addresses in."""

    address: NonEmptyString = Field(description="Without login details.")
    profile: NonEmptyString | None = Field(
        default=None, description="The token of the stream profile that was chosen."
    )


class DeviceConfig(ConfigModel):
    """What tells a camera apart from others when its address changes."""

    mac: Annotated[str, Field(pattern=r"^[0-9a-f]{2}(:[0-9a-f]{2}){5}$")] | None = None
    serial: NonEmptyString | None = Field(
        default=None, description="The serial number it gives over ONVIF."
    )


class CameraConfig(ConfigModel):
    """A camera. Its recordings, the names given on it and whatever is found
    out about it are kept under its ID, so they stay with it when its address
    changes."""

    name: NonEmptyString | None = None
    source: NonEmptyString = Field(
        repr=False,
        description="Its stream address or the index of a camera on this "
        "computer, or an image or video file.",
    )
    exits: dict[Provider, dict[NonEmptyString, Point | Literal["auto"]]] = Field(
        default_factory=dict,
        repr=False,
        description="Per identity provider, the places it knows that this "
        "camera sees individuals come out of, and where: a point as x, y "
        "fractions of the picture's width and height, or 'auto' to find that "
        "point by itself (`individuals.places.finding`). The individual first "
        "seen with its outline over that point gets the name that the provider "
        "gave it at the place.",
    )
    readers: tuple[ReaderName, ...] = Field(
        default=(),
        description="The readers (`individuals.readers`) that read this "
        "camera's pictures. The models of one that reads no camera are not "
        "opened.",
    )

    onvif: OnvifConfig | None = None
    device: DeviceConfig | None = None

    @field_validator("source")
    @classmethod
    def supported_source(cls, value: str) -> str:
        value = value.strip()
        source_kind(value)
        return value

    @property
    def live(self) -> bool:
        """Whether its pictures come as they are taken, and never end."""
        return source_kind(self.source) == "stream"


class OnnxConfig(ConfigModel):
    provider: NonEmptyString | None = None
    winml: bool = True
    opset: PositiveInt = 20


class Config(ConfigModel):
    """All that a person sets. What only the web application uses, such as names
    and presets, is here too, so that nothing has to be kept in step."""

    schema_url: str | None = Field(default=None, alias="$schema")
    language: NonEmptyString | None = Field(
        default=None, description="Language of the web application, such as nl."
    )
    cameras: dict[Id, CameraConfig] = Field(
        description="Every camera by its ID, whether or not a detector watches it.",
        json_schema_extra=ONLY_IDS,
    )
    detectors: dict[Id, DetectorConfig] = Field(
        min_length=1, json_schema_extra=ONLY_IDS
    )
    recipients: dict[Id, RecipientConfig] = Field(
        default_factory=dict,
        description="Who detectors can alert (`exporters.telegram`).",
        json_schema_extra=ONLY_IDS,
    )
    alarm: AlarmConfig | None = None
    ai_connections: dict[Id, AiConnectionConfig] = Field(
        default_factory=dict,
        description="Whom detectors can ask about an event (`vlm`).",
        json_schema_extra=ONLY_IDS,
    )
    providers: ProvidersConfig = Field(
        default_factory=ProvidersConfig,
        description="What else knows the individuals, such as who is at the "
        "places marked on a camera (`exits`). It takes the web application.",
    )
    individuals: dict[Id, IndividualsConfig] = Field(
        default_factory=dict,
        description="Per kind of individual, such as cow, how to follow those on "
        "the cameras of every detector that tracks and outlines them, and say "
        "who each is. A name belongs to a kind: cow 412 is not goat 412.",
        json_schema_extra=ONLY_IDS,
    )
    onnx: OnnxConfig = Field(default_factory=OnnxConfig)
    health: HealthcheckConfig | None = None

    @model_validator(mode="before")
    @classmethod
    def present_form(cls, value: object) -> object:
        if isinstance(value, dict) and isinstance(value.get("detectors"), list):
            raise ValueError(
                "These settings have the form of version 1.0. The web application "
                "converts them when it starts; MIGRATION.md tells how to by hand"
            )
        return value

    @field_validator("cameras")
    @classmethod
    def cameras_once(cls, value: dict[str, CameraConfig]) -> dict[str, CameraConfig]:
        sources = Counter(camera.source for camera in value.values())
        if any(count > 1 for count in sources.values()):
            raise ValueError("Two cameras have the same source")
        return value

    @model_validator(mode="after")
    def known_ids(self) -> Config:
        for name, detector in self.detectors.items():
            alerts = {alert.recipient for alert in detector.exporters.telegram}
            asked = {question.connection for question in detector.vlm} - {None}
            for kind, used, known in (
                ("camera", detector.cameras.keys(), self.cameras),
                ("recipient", alerts, self.recipients),
                ("AI connection", asked, self.ai_connections),
            ):
                if unknown := used - known.keys():
                    raise ValueError(
                        f"{name} has an unknown {kind}: {min(map(str, unknown))}"
                    )
            if detector.exporters.alarm and self.alarm is None:
                raise ValueError(f"{name} rings an alarm that is not set up")
        return self

    @model_validator(mode="after")
    def files_or_streams(self) -> Config:
        for detector in self.detectors.values():
            if len({self.cameras[camera].live for camera in detector.cameras}) > 1:
                raise ValueError(
                    "Put finite files and live streams in separate detector definitions"
                )
        return self

    @model_validator(mode="after")
    def tracked_individuals(self) -> Config:
        labels = Counter(
            label for rules in self.individuals.values() for label in {*rules.labels}
        )
        for label, kinds in labels.items():
            if kinds > 1:
                raise ValueError(f"Two kinds of individuals have the label {label}")
        if self.individuals and not any(
            detector.follows_individuals for detector in self.detectors.values()
        ):
            raise ValueError(
                "Recognising individuals needs a detector with object tracking and a "
                'segmentation model: set "tracking": true and "task": "segment"'
            )
        return self

    def questions(
        self, detector: DetectorConfig
    ) -> tuple[tuple[VLMConfig, AiConnectionConfig], ...]:
        """What a detector asks about an event, and whom; not what still waits
        for a connection."""
        return tuple(
            (question, self.ai_connections[question.connection])
            for question in detector.vlm
            if question.connection is not None
        )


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
