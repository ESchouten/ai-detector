"""Presets: what a detector looks for, how a kind of individual is followed,
and what a kind is, each as a file.

- `detector/<preset>.json` holds a detector without what each installation
  chooses for itself: its name, cameras, whom it alerts and which AI it asks.
  Version 1.0 reads these files too, so they keep their form.
- `identity/<preset>.json` holds `individuals` for one kind and, when it
  brings one, the detector that follows them.
- `kind/<kind>.json` holds what the kind is called, what setup offers for it
  and what can be known of one, in English with translations.

A file `<preset>.<mode>.json` beside `<preset>.json` is one of its modes and
says only what that mode changes. An installation's own files are in `presets/`
beside its settings (`presets/` itself, `presets/identity/` and
`presets/kind/`) and replace a whole folder. Else those that came with this
version hold, and what is published since.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Self

import httpx
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from aidetector.configuration.common import (
    ConfigModel,
    Id,
    NonEmptyString,
    PositiveDuration,
)
from aidetector.configuration.detectors import (
    DetectionConfig,
    DetectorConfig,
    DinoConfig,
    DiskConfig,
    MediaConfig,
    VLMConfig,
    WebhookConfig,
    YoloConfig,
)
from aidetector.configuration.individuals import IndividualsConfig
from aidetector.server.problems import Problem
from aidetector.server.settings.model import Json, changed, faults, version, written

logger = logging.getLogger(__name__)

PUBLISHED = "https://api.github.com/repos/ESchouten/ai-detector/contents/config"


def _one_or_more(value: object) -> object:
    if value is None:
        return []
    return [value] if isinstance(value, dict) else value


# ---- detectors --------------------------------------------------------------------------


class AlertLook(MediaConfig):
    """How the alerts of a detector look; whom it alerts is not a preset's."""

    alert_every: int = Field(default=1, gt=0)
    include_video: bool = True
    timeout: PositiveDuration = 30


class PresetExporters(ConfigModel):
    disk: tuple[DiskConfig, ...] = ()
    telegram: AlertLook | None = None
    webhook: tuple[WebhookConfig, ...] = ()

    several = field_validator("disk", "webhook", mode="before")(_one_or_more)


class PresetDetector(ConfigModel):
    kind: Id | None = None
    facts: tuple[NonEmptyString, ...] = ()
    detection: DetectionConfig = DetectionConfig()
    yolo: YoloConfig | None = None
    dino: DinoConfig | None = None
    vlm: tuple[VLMConfig, ...] = ()
    exporters: PresetExporters = PresetExporters()

    @field_validator("vlm", mode="before")
    @classmethod
    def questions(cls, value: object) -> object:
        """Up to version 1.0 a question without a connection had an empty key."""
        questions = _one_or_more(value)
        if not isinstance(questions, list):
            return questions
        return [
            {k: v for k, v in q.items() if (k, v) != ("key", None)}
            if isinstance(q, dict)
            else q
            for q in questions
        ]


def detection_of(detector: DetectorConfig | PresetDetector) -> Json:
    """What a preset gives a detector: not its name, cameras, question and
    delivery."""
    given = written(detector)
    return {
        "detection": {},
        **{key: given[key] for key in ("detection", "yolo", "dino") if key in given},
    }


def detection_version(detector: DetectorConfig | PresetDetector) -> str:
    """Names those settings. A detector keeps the version it was given, which
    tells later whether it still has them and whether the preset moved on."""
    return version(detection_of(detector))


# ---- identities -------------------------------------------------------------------------


class IdentityFile(ConfigModel):
    individuals: dict[Id, IndividualsConfig] = Field(min_length=1, max_length=1)
    detector: PresetDetector | None = None

    @model_validator(mode="after")
    def follows(self) -> Self:
        yolo = self.detector.yolo if self.detector else None
        if self.detector and not (yolo and yolo.tracking and yolo.task == "segment"):
            raise ValueError(
                'its detector follows and outlines: "tracking": true and "task": "segment"'
            )
        return self


@dataclass(frozen=True)
class IdentityPreset:
    kind: str
    individuals: IndividualsConfig
    detector: PresetDetector | None

    @cached_property
    def version(self) -> str:
        return identity_version(self.individuals, self.detector)

    @cached_property
    def models(self) -> list[str]:
        """All that its installation needs."""
        detector = detector_models(self.detector) if self.detector else []
        return identity_models(self.individuals) + detector


def identity_version(
    individuals: IndividualsConfig, detector: DetectorConfig | PresetDetector | None
) -> str:
    """Names the settings an identity preset gives, with its detector's."""
    given = {k: v for k, v in written(individuals).items() if k != "preset"}
    if detector:
        given["detector"] = detection_of(detector)
    return version(given)


def identity_models(individuals: IndividualsConfig) -> list[str]:
    readers = individuals.readers.values()
    return [
        *([individuals.model] if individuals.model else []),
        individuals.pictures.model,
        *(model for reader in readers for model in (reader.finder, reader.reader)),
    ]


def detector_models(detector: DetectorConfig | PresetDetector) -> list[str]:
    return [part.model for part in (detector.yolo, detector.dino) if part]


# ---- kinds ------------------------------------------------------------------------------


class FileModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    """A newer file may tell more than this version asks."""


class KindWords(FileModel):
    """What a language calls them, as a dictionary has it and as it stands
    within a sentence. The app's own sentences take these in."""

    one: str
    a: str
    """One of them, as what is chosen or tapped: a cow."""
    many: str
    place: str | None = None
    """Where they are, as the title of that part of the app: the barn."""
    tasks: dict[str, str] = {}
    """What the detector presets that setup offers detect, by preset."""
    now: dict[str, str] = {}
    """What one is when such a preset finds her, by preset: in heat."""
    done: dict[str, str] = {}
    """What she is once a person did what that asks for: inseminated."""
    ask: dict[str, str] = {}
    """What there is to know of what was done: with which bull."""


class Kind(FileModel):
    presets: dict[str, tuple[str, ...]]
    """The detector presets that are about them, each with the facts that its
    alerts tell of one that is recognised."""
    go: frozenset[str] = frozenset()
    """Those for which somebody has to go and look at once, also at night."""
    best: dict[str, tuple[float, float]] = {}
    """When it is best to do what a preset asks for: from and until so many
    hours after it began."""
    words: dict[str, KindWords]

    @field_validator("words")
    @classmethod
    def in_english(cls, words: dict[str, KindWords]) -> dict[str, KindWords]:
        """The words for a language that the file does not have."""
        if "en" not in words:
            raise ValueError("it needs words in English")
        return words

    def called(self, language: str | None) -> KindWords:
        return self.words.get(language or "en", self.words["en"])


def name_of(preset: str) -> str:
    """A name from a preset's file, `cow-catcher` for Cow Catcher."""
    return " ".join(word.capitalize() for word in re.split(r"[-_.\s]+", preset))


def detects(kinds: Mapping[str, Kind], preset: str, language: str | None) -> str:
    """What a detector preset is called for a person: what it detects, in the
    words of the kind that it is about."""
    for kind in kinds.values():
        if task := kind.called(language).tasks.get(preset):
            return task
    return name_of(preset)


# ---- reading the files ------------------------------------------------------------------


type Read[T] = Callable[[str, Any], T]
"""Reads a file by its name without the ending, and its value."""


def _checked[T](id: str, value: Any, read: Read[T]) -> T:
    try:
        return read(id, value)
    except ValidationError as error:
        raise Problem(
            "invalid_preset", file=f"{id}.json", detail=faults(error)
        ) from None


def _kind(_: str, value: Any) -> Kind:
    return Kind.model_validate(value)


def _identity(_: str, value: Any) -> IdentityPreset:
    file = IdentityFile.model_validate(value)
    [(kind, individuals)] = file.individuals.items()
    detector = file.detector and changed(file.detector, kind=kind)
    return IdentityPreset(kind, individuals, detector)


def _laid_over(given: Any, change: Any) -> Any:
    """What is given, with a change that says only what is different."""
    if not (isinstance(given, dict) and isinstance(change, dict)):
        return change
    return given | {k: _laid_over(given.get(k), v) for k, v in change.items()}


def _with_whole_modes(files: Json) -> Json:
    """The files of a folder, in which a mode has the rest of its preset too."""

    def whole(id: str, value: Any) -> Any:
        preset, _, mode = id.partition(".")
        return _laid_over(files.get(preset, {}), value) if mode else value

    return {id: whole(id, value) for id, value in sorted(files.items())}


def _in_folder[T](directory: Path, read: Read[T]) -> dict[str, T]:
    files = {}
    try:
        for path in directory.iterdir():
            if path.suffix == ".json":
                files[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        raise Problem("unreadable_presets", folder=str(directory)) from None
    except ValueError:
        raise Problem(
            "invalid_preset", file=path.name, detail="not valid JSON"
        ) from None
    return {
        id: _checked(id, value, read) for id, value in _with_whole_modes(files).items()
    }


async def published[T](
    client: httpx.AsyncClient, url: str, read: Read[T]
) -> dict[str, T]:
    """The presets published in a folder, which GitHub lists. One that this
    version cannot use is left out: an older installation keeps what it has."""
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "ai-detector"}

    async def fetched(url: str) -> Any:
        return (await client.get(url, headers=headers)).raise_for_status().json()

    files = {}
    for entry in await fetched(url):
        name, address = entry.get("name", ""), entry.get("download_url")
        if name.endswith(".json") and address:
            files[name.removesuffix(".json")] = await fetched(address)
    found = {}
    for id, value in _with_whole_modes(files).items():
        try:
            found[id] = _checked(id, value, read)
        except Problem as problem:
            logger.warning("Left out a published preset: %s", problem.params)
    return found


@dataclass
class Folder[T]:
    """One of the three folders of presets."""

    name: str
    own: Path
    bundled: Path
    read: Read[T]
    newer: dict[str, T] = field(default_factory=dict)
    """As published, last fetched while the server runs."""

    @property
    def has_own(self) -> bool:
        return self.own.is_dir() and any(self.own.glob("*.json"))

    def all(self) -> dict[str, T]:
        if self.has_own:
            return _in_folder(self.own, self.read)
        found = {**_in_folder(self.bundled, self.read), **self.newer}
        return dict(sorted(found.items()))

    def valid(self) -> dict[str, T]:
        """None while a file of them is invalid."""
        try:
            return self.all()
        except Problem:
            return {}

    def get(self, id: str, mode: str | None = None) -> T:
        try:
            return self.all()[in_mode(id, mode)]
        except KeyError:
            raise Problem("preset_gone", status=404) from None

    async def fetch(self, client: httpx.AsyncClient, source: str) -> None:
        if not self.has_own:
            self.newer = await published(client, f"{source}/{self.name}", self.read)


def bundled_directory() -> Path:
    """The presets that come with the server: in the image, the package or
    the checkout."""
    if chosen := os.environ.get("AIDETECTOR_BUNDLED_PRESETS"):
        return Path(chosen)
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / "config"
    return Path(__file__).resolve().parents[5] / "config"


class Presets:
    def __init__(self, own: Path, preview: bool, bundled: Path | None = None):
        """`own` is the installation's folder. A preview keeps the presets it
        was built with, unless told where newer ones are."""
        bundled = bundled or bundled_directory()
        self.source = os.environ.get(
            "AIDETECTOR_PRESETS_URL", "" if preview else PUBLISHED
        )
        self.kinds = Folder("kind", own / "kind", bundled / "kind", _kind)
        self.detectors = Folder("detector", own, bundled / "detector", self._detector)
        self.identities = Folder(
            "identity", own / "identity", bundled / "identity", _identity
        )

    def kind_of(self, preset: str) -> str | None:
        """The kind a detector preset is about, also in one of its modes; none
        for a general one."""
        preset = preset.partition(".")[0]
        kinds = self.kinds.valid().items()
        return next((kind for kind, known in kinds if preset in known.presets), None)

    def _detector(self, id: str, value: Any) -> PresetDetector:
        """Version 1.0 refuses a preset that says its kind and facts, so the
        kind's file does."""
        preset = PresetDetector.model_validate(value)
        kind = preset.kind or self.kind_of(id)
        if not kind:
            return preset
        known = self.kinds.valid().get(kind)
        facts = known.presets.get(id.partition(".")[0], ()) if known else ()
        return changed(preset, kind=kind, facts=preset.facts or facts)

    async def fetch(self, client: httpx.AsyncClient) -> None:
        """What is published now, for an installation that takes it."""
        if self.source:
            await self.kinds.fetch(client, self.source)
            await self.detectors.fetch(client, self.source)
            await self.identities.fetch(client, self.source)


# ---- modes ------------------------------------------------------------------------------


def in_mode(id: str, mode: str | None) -> str:
    """The file of a preset, or of one of its modes."""
    return f"{id}.{mode}" if mode else id


def with_modes(files: Iterable[str]) -> dict[str, list[str]]:
    """The presets to choose, each with its modes."""
    known = sorted(files)
    found: dict[str, list[str]] = {}
    for file in known:
        preset, dot, mode = file.partition(".")
        if dot and preset in known:
            found.setdefault(preset, []).append(mode)
        else:
            found.setdefault(file, [])
    return found
