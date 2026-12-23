"""Presets: ready settings for a detector or for following a kind of
individual, and how saved settings keep following them.

A detector preset is a detector without what each installation chooses for
itself: its name, cameras, whom it alerts and which AI it asks. An identity
preset holds `individuals` for one kind and, when it brings one, the detector
that follows them. A file `<preset>.<mode>.json` beside `<preset>.json` is one
of that preset's modes. Released apps of version 1.0 read the published
detector presets too, so those files keep their form.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

import httpx

from aidetector.server.kinds import kind_of_preset
from aidetector.server.problems import Problem
from aidetector.server.settings.form import (
    Json,
    complete_detector,
    detector_settings,
    new_id,
    normalized,
    preset_version,
    unique_name,
    version,
)

logger = logging.getLogger(__name__)

PUBLISHED = "https://api.github.com/repos/ESchouten/ai-detector/contents/config/detector?ref=main"


@dataclass(frozen=True)
class DetectorPreset:
    id: str
    """Its file's name: `cow-catcher`, or `cow-catcher.low-power` for a mode."""
    detector: Json
    telegram: Json | None = None
    """Replaces the defaults in each Telegram alert of a detector that follows it."""


@dataclass(frozen=True)
class IdentityPreset:
    id: str
    kind: str
    individuals: Json
    detector: Json | None = None


@dataclass(frozen=True)
class Choice:
    """A preset to choose, with the modes it has."""

    id: str
    modes: tuple[str, ...] = ()


def file_of(id: str, mode: str | None) -> str:
    """The preset file that is chosen: the preset's own, or one of its modes'."""
    return f"{id}.{mode}" if mode else id


def _mode(id: str, ids: set[str]) -> tuple[str, str] | None:
    preset, dot, mode = id.partition(".")
    return (preset, mode) if dot and preset in ids else None


def choices(ids: Iterable[str]) -> list[Choice]:
    """A preset's modes are chosen with the preset, not beside it."""
    known = set(ids)
    modes = [found for id in known if (found := _mode(id, known))]
    return [
        Choice(id, tuple(sorted(mode for preset, mode in modes if preset == id)))
        for id in sorted(known)
        if not _mode(id, known)
    ]


# ---- reading preset files ---------------------------------------------------------------


def _invalid(file: str, reason: str) -> Problem:
    return Problem("invalid_preset", file=file, detail=reason)


def _preset_settings(file: str, value: Any) -> tuple[Json, Json | None]:
    if not isinstance(value, dict):
        raise _invalid(file, "a preset holds a detector")
    settings = dict(value)
    vlm = settings.pop("vlm", [])
    exporters = dict(settings.pop("exporters", None) or {})
    telegram = exporters.pop("telegram", None)
    if isinstance(telegram, dict) and "recipient" in telegram:
        raise _invalid(file, "Telegram settings in a preset leave out the recipient")
    questions = [
        # Up to version 1.0 a question without a connection said so with an empty key.
        {k: v for k, v in question.items() if not (k == "key" and v is None)}
        for question in (vlm if isinstance(vlm, list) else [vlm])
    ]
    # A camera and a recipient only for the check of the settings.
    checked = {
        **settings,
        "cameras": {"camera": {}},
        "vlm": questions,
        "exporters": {
            **exporters,
            **(
                {"telegram": {**telegram, "recipient": "recipient"}} if telegram else {}
            ),
        },
    }
    try:
        normalized(
            {
                "cameras": {"camera": {"source": "camera.mp4"}},
                "detectors": {"detector": checked},
                "recipients": {"recipient": {"token": "t", "chat": "c"}},
            }
        )
    except Problem as problem:
        raise _invalid(file, str(problem.params.get("detail", ""))) from None
    detector = complete_detector({**checked, "cameras": {}})
    detector["exporters"]["telegram"] = []
    return detector, telegram


def detector_preset(file: str, value: Any) -> DetectorPreset:
    """A preset that does not say which kind it is about gets that from the
    kind: version 1.0 refuses what it does not know."""
    id = PurePosixPath(file).name.removesuffix(".json")
    detector, telegram = _preset_settings(file, value)
    if not detector.get("kind") and (kind := kind_of_preset(id)):
        detector["kind"] = kind
    return DetectorPreset(id, detector, telegram)


def identity_preset(file: str, value: Any) -> IdentityPreset:
    """Its individuals are checked beside the detector it brings, or one that
    follows them as the installation must have."""
    id = PurePosixPath(file).name.removesuffix(".json")
    if (
        not isinstance(value, dict)
        or "individuals" not in value
        or set(value) - {"individuals", "detector"}
    ):
        raise _invalid(
            file, 'an identity preset holds "individuals" and perhaps "detector"'
        )
    brought = None
    if value.get("detector") is not None:
        brought, _ = _preset_settings(file, value["detector"])
        yolo = brought.get("yolo") or {}
        if not yolo.get("tracking") or yolo.get("task") != "segment":
            raise _invalid(
                file,
                'its detector follows and outlines: "tracking": true and "task": "segment"',
            )
    follows = {"yolo": {"model": "model.pt", "task": "segment", "tracking": True}}
    try:
        kinds = normalized(
            {
                "cameras": {"camera": {"source": "camera.mp4"}},
                "detectors": {
                    "detector": {**(brought or follows), "cameras": {"camera": {}}}
                },
                "individuals": value["individuals"],
            }
        )["individuals"]
    except Problem as problem:
        raise _invalid(file, str(problem.params.get("detail", ""))) from None
    if len(kinds) != 1:
        raise _invalid(file, "an identity preset is for one kind of individual")
    [(kind, individuals)] = kinds.items()
    return IdentityPreset(
        id, kind, individuals, brought and {**brought, "kind": kind}
    )


def _read_folder(directory: Path, read) -> list:
    try:
        files = sorted(
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix == ".json"
        )
    except OSError:
        raise Problem("unreadable_presets", folder=str(directory)) from None
    presets = []
    for path in files:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raise _invalid(path.name, "not valid JSON") from None
        presets.append(read(path.name, value))
    return presets


def bundled_directory() -> Path:
    """The presets that come with the server: in the checkout, the package or the image."""
    if chosen := os.environ.get("AIDETECTOR_BUNDLED_PRESETS"):
        return Path(chosen)
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / "config"
    return Path(__file__).resolve().parents[5] / "config"


def _published_source(preview: bool) -> str:
    """Where newer presets are published; none for a preview, which keeps
    the presets it was built with."""
    return os.environ.get("AIDETECTOR_PRESETS_URL", "" if preview else PUBLISHED)


@dataclass
class Presets:
    """The presets of an installation: its own in `presets/` beside the
    settings, else the bundled ones with what is published since."""

    own: Path
    bundled: Path = field(default_factory=bundled_directory)
    preview: bool = True
    published: list[DetectorPreset] = field(default_factory=list)
    """As last fetched while the server runs."""

    def _has_own(self) -> bool:
        return self.own.is_dir() and any(
            path.suffix == ".json" for path in self.own.iterdir()
        )

    def detectors(self) -> list[DetectorPreset]:
        if self._has_own():
            return _read_folder(self.own, detector_preset)
        bundled = _read_folder(self.bundled / "detector", detector_preset)
        newer = {preset.id: preset for preset in self.published}
        return sorted(
            [
                *newer.values(),
                *(preset for preset in bundled if preset.id not in newer),
            ],
            key=lambda preset: preset.id,
        )

    def identities(self) -> list[IdentityPreset]:
        own = self.own / "identity"
        return _read_folder(
            own if own.is_dir() else self.bundled / "identity", identity_preset
        )

    def valid_detectors(self) -> list[DetectorPreset]:
        """None while a file of them is invalid."""
        try:
            return self.detectors()
        except Problem:
            return []

    def valid_identities(self) -> list[IdentityPreset]:
        try:
            return self.identities()
        except Problem:
            return []

    def detector(self, id: str, mode: str | None) -> DetectorPreset:
        file = file_of(id, mode)
        for preset in self.detectors():
            if preset.id == file:
                return preset
        raise Problem("preset_gone", status=404)

    def identity(self, id: str, mode: str | None) -> IdentityPreset:
        file = file_of(id, mode)
        for preset in self.identities():
            if preset.id == file:
                return preset
        raise Problem("preset_gone", status=404)

    async def followed(self, client: httpx.AsyncClient) -> list[DetectorPreset]:
        """The presets detectors follow: this installation's own, else the
        published ones, fetched now."""
        source = _published_source(self.preview)
        if not source or self._has_own():
            return self.detectors()
        self.published = await published(client, source)
        return self.published


async def published(client: httpx.AsyncClient, url: str) -> list[DetectorPreset]:
    """The presets published for every installation, from a folder listing in
    GitHub's format. One this version cannot use is left out, so that an older
    installation keeps what it has."""
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "ai-detector"}
    listing = (await client.get(url, headers=headers)).raise_for_status().json()
    presets = []
    for entry in listing:
        name, download = entry.get("name", ""), entry.get("download_url")
        if not name.endswith(".json") or not download:
            continue
        value = (await client.get(download, headers=headers)).raise_for_status().json()
        try:
            presets.append(detector_preset(name, value))
        except Problem as problem:
            logger.warning(
                "Skipped a published preset this version cannot use: %s", problem.params
            )
    return presets


# ---- models a preset names ----------------------------------------------------------------


def identity_models(individuals: Json) -> list[str]:
    models = [
        individuals.get("model"),
        (individuals.get("pictures") or {}).get("model"),
    ]
    for reader in (individuals.get("readers") or {}).values():
        models += [reader.get("finder"), reader.get("reader")]
    return [model for model in models if isinstance(model, str)]


def _cached(data: Path, model: str) -> Path | None:
    """Where the detector keeps a model named by a link (`model_assets.py`)."""
    url = urlsplit(model)
    name = PurePosixPath(url.path).name
    if url.scheme not in {"http", "https"} or not re.search(
        r"\.(?:pt|onnx|engine)$", name
    ):
        return None
    return data / "models" / hashlib.sha256(model.encode()).hexdigest()[:16] / name


async def downloadable(
    client: httpx.AsyncClient, data: Path, models: Iterable[str | None]
) -> bool:
    """Whether every model can be had now: one that is a file, kept already or
    none always can. A detector moves to a preset only then, since a model that
    cannot be fetched would stop its monitoring."""
    for model in models:
        if not model or not re.match(r"^https?://", model, re.IGNORECASE):
            continue
        kept = _cached(data, model)
        if kept and kept.is_file() and kept.stat().st_size > 0:
            continue
        try:
            async with client.stream(
                "GET", model, headers={"Range": "bytes=0-0"}
            ) as answer:
                if not answer.is_success:
                    return False
        except httpx.HTTPError:
            return False
    return True


def detector_models(detector: Json | None) -> list[str | None]:
    if not detector:
        return []
    return [
        (detector.get("yolo") or {}).get("model"),
        (detector.get("dino") or {}).get("model"),
    ]


# ---- settings that follow presets ---------------------------------------------------------


def from_preset(preset: DetectorPreset, id: str, mode: str | None) -> Json:
    """The detector a preset gives, which follows it as it was chosen."""
    return {
        **preset.detector,
        "preset": {
            "id": id,
            "mode": mode or None,
            "version": preset_version(preset.detector),
        },
    }


def identity_version(individuals: Json, detector: Json | None) -> str:
    """Names the settings an identity preset gives, with its detector's."""
    settings = {key: value for key, value in individuals.items() if key != "preset"}
    if detector is not None:
        settings["detector"] = detector_settings(detector)
    return version(settings)


def identity_detector(settings: Json, kind: str) -> str | None:
    """The detector a preset brought that a kind of individual follows."""
    id = ((settings["individuals"].get(kind) or {}).get("preset") or {}).get("detector")
    return id if id in settings["detectors"] else None


def followed_kind(settings: Json, detector: str) -> str | None:
    """The kind of individual a preset brought this detector for, if one did."""
    return next(
        (
            kind
            for kind in settings["individuals"]
            if identity_detector(settings, kind) == detector
        ),
        None,
    )


def forget_changed(settings: Json) -> Json:
    """Detectors and identities whose settings were changed outside the app
    follow no preset."""
    for detector in settings["detectors"].values():
        preset = detector.get("preset")
        if preset and preset.get("version") != preset_version(detector):
            del detector["preset"]
    for kind, individuals in settings["individuals"].items():
        following = identity_detector(settings, kind)
        detector = settings["detectors"][following] if following else None
        preset = individuals.get("preset")
        if preset and preset.get("version") != identity_version(individuals, detector):
            del individuals["preset"]
    return settings


def turn_off_identity(settings: Json, kind: str) -> None:
    if following := identity_detector(settings, kind):
        del settings["detectors"][following]
    settings["individuals"].pop(kind, None)


def apply_identity(
    settings: Json,
    preset: IdentityPreset,
    id: str,
    mode: str | None,
    auto_update: bool = True,
    watched: Json | None = None,
) -> None:
    """Follow the kind a preset is for as it sets that. Its detector goes to
    the cameras `watched`, or stays on those it has. What belongs to the
    installation stays: the providers, and the places and readers of each camera."""
    existing = identity_detector(settings, preset.kind)
    cameras = (
        watched
        if watched is not None
        else (settings["detectors"][existing]["cameras"] if existing else {})
    )
    if existing:
        del settings["detectors"][existing]
    following = (
        (existing or new_id("detector", settings["detectors"]))
        if preset.detector
        else None
    )
    settings["individuals"][preset.kind] = {
        **preset.individuals,
        "preset": {
            "id": id,
            "mode": mode or None,
            "version": identity_version(preset.individuals, preset.detector),
            "auto_update": auto_update,
            "detector": following,
        },
    }
    if not preset.detector or not following:
        return
    if not cameras:
        raise Problem("choose_a_camera")
    taken = [other["name"] for other in settings["detectors"].values()]
    name = unique_name(identity_name(preset), taken)
    settings["detectors"][following] = {
        **preset.detector,
        "name": name,
        "cameras": cameras,
    }


def identity_name(preset: IdentityPreset) -> str:
    """The name of the detector an identity preset brings, until a person renames it."""
    return " ".join(word.capitalize() for word in re.split(r"[-_.\s]+", preset.id))


def refit_identity(saved: Any, presets: list[IdentityPreset]) -> Json | None:
    """Settings that cannot be read, with each kind of individual as the preset
    it follows sets that now: a newer version may ask for other identity
    settings than the one that saved them. None when that does not help."""
    if not isinstance(saved, dict) or not isinstance(saved.get("individuals"), dict):
        return None
    kinds: dict[str, Any] = saved["individuals"]
    refitted = []
    for kind, individuals in kinds.items():
        followed = individuals.get("preset") if isinstance(individuals, dict) else None
        if not isinstance(followed, dict) or not isinstance(followed.get("id"), str):
            continue
        file = file_of(followed["id"], followed.get("mode"))
        own = next((p for p in presets if p.kind == kind and p.id == file), None)
        if own:
            refitted.append((own, followed))
    if not refitted:
        return None
    try:
        settings = normalized(
            {
                **saved,
                "individuals": {
                    **kinds,
                    **{
                        preset.kind: {
                            **preset.individuals,
                            "preset": {**followed, "version": "unknown"},
                        }
                        for preset, followed in refitted
                    },
                },
            }
        )
        for preset, followed in refitted:
            apply_identity(
                settings,
                preset,
                followed["id"],
                followed.get("mode"),
                followed.get("auto_update", True),
            )
        return settings
    except Problem:
        return None


def newer_identities(
    settings: Json, presets: list[IdentityPreset]
) -> list[IdentityPreset]:
    """The presets a kind follows that have settings it lacks, unless a person
    switched taking those off."""
    newer = []
    for preset in presets:
        followed = (settings["individuals"].get(preset.kind) or {}).get("preset")
        if (
            followed
            and followed.get("auto_update") is not False
            and preset.id == file_of(followed["id"], followed.get("mode"))
            and followed.get("version")
            != identity_version(preset.individuals, preset.detector)
        ):
            newer.append(preset)
    return newer


def as_followed(settings: Json, preset: IdentityPreset) -> IdentityPreset:
    """The preset as identities that follow it have it now: what saving keeps
    when its newer settings are not taken."""
    saved = settings["individuals"].get(preset.kind)
    followed = (saved or {}).get("preset")
    if not followed or file_of(followed["id"], followed.get("mode")) != preset.id:
        return preset
    following = identity_detector(settings, preset.kind)
    return IdentityPreset(
        preset.id,
        preset.kind,
        {key: value for key, value in saved.items() if key != "preset"},
        settings["detectors"][following] if following else None,
    )


def _followed_preset(
    detector: Json, presets: list[DetectorPreset]
) -> DetectorPreset | None:
    preset = detector.get("preset")
    if not preset:
        return None
    file = file_of(preset["id"], preset.get("mode"))
    return next((p for p in presets if p.id == file), None)


def with_preset_telegram(detector: Json, presets: list[DetectorPreset]) -> Json:
    """The detector with what its preset sets for Telegram alerts in place of their defaults."""
    preset = _followed_preset(detector, presets)
    if not preset or not preset.telegram:
        return detector
    exporters = detector["exporters"]
    telegram = [{**alert, **preset.telegram} for alert in exporters["telegram"]]
    return {**detector, "exporters": {**exporters, "telegram": telegram}}


def _updated(detector: Json, presets: list[DetectorPreset]) -> Json:
    """The detector with the current detection and Telegram settings of its
    preset, unless a person switched that off. Its name, cameras, recipients,
    other delivery and AI check stay. The same detector when it has those already."""
    preset = _followed_preset(detector, presets)
    if (
        not detector.get("preset")
        or not preset
        or detector["preset"].get("auto_update") is False
    ):
        return detector
    following = with_preset_telegram(
        {
            **preset.detector,
            "name": detector["name"],
            "cameras": detector["cameras"],
            "vlm": detector["vlm"],
            "exporters": detector["exporters"],
            "preset": {
                **detector["preset"],
                "version": preset_version(preset.detector),
            },
        },
        presets,
    )
    return detector if following == detector else following


def newer_presets(
    settings: Json, presets: list[DetectorPreset]
) -> list[DetectorPreset]:
    """The presets that would change a detector that follows them."""
    return [
        preset
        for preset in presets
        if any(_updated(d, [preset]) is not d for d in settings["detectors"].values())
    ]


def follow_presets(settings: Json, presets: list[DetectorPreset]) -> list[str]:
    """Bring each detector that follows a preset up to date; the names of those that changed."""
    changed = []
    for id, detector in list(settings["detectors"].items()):
        settings["detectors"][id] = _updated(detector, presets)
        if settings["detectors"][id] is not detector:
            changed.append(detector["name"])
    return changed
