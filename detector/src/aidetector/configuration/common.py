"""What several settings have in common, without loading files or inspecting
hardware."""

from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import (
    AfterValidator,
    AnyHttpUrl,
    AnyUrl,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    TypeAdapter,
    UrlConstraints,
    ValidationError,
)
from pydantic.config import JsonDict

Probability = Annotated[float, Field(ge=0, le=1)]
Duration = Annotated[float, Field(ge=0)]
PositiveDuration = Annotated[float, Field(gt=0)]
PaddingRatio = Annotated[float, Field(ge=0)]
PositiveInt = Annotated[int, Field(gt=0)]
NonEmptyString = Annotated[str, Field(min_length=1, pattern=r"\S")]
ClockTime = Annotated[str, Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")]
# Names a camera, a detector or a service wherever something is kept or told
# about it, also in file names. The web application makes them up; by hand any
# word will do.
Id = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]{0,31}$")]
# In the schema a pattern alone lets other names pass unread.
ONLY_IDS: JsonDict = {"additionalProperties": False}
# Says who gave a name, and starts its files in a sighting.
ReaderName = Annotated[str, Field(pattern=r"^[a-z][a-z0-9-]*$")]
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


def one_or_more(value: object) -> object:
    if value is None:
        return []
    if isinstance(value, (str, dict)):
        return [value]
    return value


def or_one(model: Any) -> BeforeValidator:
    """Reads one, or null for none, where a list of them belongs."""
    return BeforeValidator(
        one_or_more, json_schema_input_type=model | list[model] | None
    )


class ConfigModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, allow_inf_nan=False, validate_default=True
    )


class PresetConfig(ConfigModel):
    """The preset that settings come from. The web application gives them its
    newer settings, for as long as they are still the ones it gave."""

    id: NonEmptyString
    mode: NonEmptyString | None = Field(
        default=None, description="The preset's mode, such as low-power."
    )
    version: NonEmptyString = Field(
        description="Names the settings that the preset gave."
    )
    auto_update: bool = Field(
        default=True, description="Take the preset's newer settings by itself."
    )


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


def _http_url(value: str) -> str:
    try:
        _HTTP_URL.validate_python(value, strict=True)
    except ValidationError:
        raise ValueError("The URL is invalid; use HTTP(S) with a valid host") from None
    return value


OnnxFile = Annotated[NonEmptyString, AfterValidator(_onnx_file)]
CheckpointFile = Annotated[NonEmptyString, AfterValidator(_checkpoint_file)]
HttpUrl = Annotated[NonEmptyString, AfterValidator(_http_url)]


class HttpConfig(ConfigModel):
    url: HttpUrl = Field(repr=False)
    method: HttpMethod = "GET"
    timeout: PositiveDuration = 30
    headers: dict[str, str] | None = Field(default=None, repr=False)
    body: str | None = Field(default=None, repr=False)
