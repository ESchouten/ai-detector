"""Settings that follow a preset: made from it, moved on with it, and let go
of when a person changed them."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from aidetector.configuration.common import PresetConfig
from aidetector.configuration.detectors import (
    DetectorConfig,
    TelegramConfig,
    VLMConfig,
    WatchedConfig,
)
from aidetector.configuration.individuals import (
    IdentityPresetConfig,
    IndividualsConfig,
)
from aidetector.server.problems import Problem
from aidetector.server.settings.model import (
    Json,
    Settings,
    called,
    changed,
    new_id,
    read,
    unique_name,
    without,
    written,
)
from aidetector.server.settings.presets import (
    IdentityPreset,
    PresetDetector,
    classes_of,
    detection_of,
    detection_version,
    identity_version,
    in_mode,
    name_of,
)

type Watched = Mapping[str, WatchedConfig]
type DetectorPresets = Mapping[str, PresetDetector]
type IdentityPresets = Mapping[str, IdentityPreset]


@dataclass(frozen=True)
class Choice:
    """Which preset a person chose, and whether to move on with it."""

    id: str
    mode: str | None = None
    auto_update: bool = True

    @property
    def file(self) -> str:
        return in_mode(self.id, self.mode)


def _file(followed: PresetConfig | None) -> str | None:
    return in_mode(followed.id, followed.mode) if followed else None


def _there_still[P: PresetConfig](followed: P, presets: IdentityPresets) -> P:
    """The preset itself instead of a mode that it no longer has."""
    gone = _file(followed) not in presets and followed.id in presets
    return changed(followed, mode=None) if gone else followed


# ---- detectors --------------------------------------------------------------------------


def asked_through(
    questions: tuple[VLMConfig, ...], connection: str | None
) -> tuple[VLMConfig, ...]:
    """The first question about the same classes, which decides, asked through
    this connection."""
    first = {question.classes: question for question in reversed(questions)}
    return tuple(
        changed(question, connection=connection)
        if question is first[question.classes]
        else question
        for question in questions
    )


def _still_off(present: DetectorConfig, preset: PresetDetector) -> tuple[str, ...]:
    """The classes that a detector does not look for with the settings of this
    preset: those it did not look for before. A class that is new to it begins
    as the preset has it."""
    known, classes = classes_of(present), classes_of(preset)
    off = tuple(
        name
        for name in classes
        if name in (present if name in known else preset).classes_off
    )
    return off if len(off) < len(classes) else preset.classes_off


def _looking(
    alerts: Iterable[TelegramConfig], preset: PresetDetector
) -> tuple[TelegramConfig, ...]:
    """Alerts that look as the preset wants, where it says how."""
    look = preset.exporters.telegram
    if not look:
        return tuple(alerts)
    return tuple(
        TelegramConfig.model_validate({**written(alert), **written(look)})
        for alert in alerts
    )


def delivering(
    preset: PresetDetector, recipients: Iterable[str] = (), alarm: bool = False
) -> Json:
    """The exporters of a new detector: it records as its preset says, or else
    in the usual way, and alerts these recipients."""
    given: Json = {"disk": [{}], **written(preset.exporters)}
    look: Json = given.pop("telegram", None) or {}
    return {
        **given,
        "telegram": [{**look, "recipient": id} for id in recipients],
        "alarm": alarm,
    }


def from_preset(
    choice: Choice,
    preset: PresetDetector,
    present: DetectorConfig | None = None,
    *,
    name: str,
    cameras: Watched,
    exporters: Json,
    questions: tuple[VLMConfig, ...] | None = None,
) -> DetectorConfig:
    """The detector a preset makes with what a person chose, or `present` with
    its settings. `questions` are those it asks in place of the preset's."""
    questions = preset.vlm if questions is None else questions
    off = _still_off(present, preset) if present else preset.classes_off
    return DetectorConfig.model_validate(
        {
            **written(preset),
            "name": name,
            "cameras": {id: written(watched) for id, watched in cameras.items()},
            "classes_off": off,
            "vlm": [written(question) for question in questions],
            "exporters": exporters,
            "preset": {
                "id": choice.id,
                **({"mode": choice.mode} if choice.mode else {}),
                "version": detection_version(preset),
                "auto_update": choice.auto_update,
            },
        }
    )


def look_as_preset(
    detector: DetectorConfig, presets: DetectorPresets
) -> DetectorConfig:
    """The detector with its alerts as the preset it follows wants them."""
    preset = presets.get(_file(detector.preset) or "")
    if not preset:
        return detector
    exporters = detector.exporters
    alerts = _looking(exporters.telegram, preset)
    if alerts == exporters.telegram:
        return detector
    return changed(detector, exporters=changed(exporters, telegram=alerts))


def _moved_on(detector: DetectorConfig, presets: DetectorPresets) -> DetectorConfig:
    """The detector with what its preset gives now, unless a person switched
    that off. What a person chose stays, and a class that is new to it brings
    its question; nothing is asked any more once the preset asks nothing. The
    same one when nothing is newer."""
    followed = detector.preset
    preset = presets.get(_file(followed) or "")
    if not followed or not preset or not followed.auto_update:
        return detector
    asked = detector.vlm if preset.vlm else ()
    if (followed.version, detector.kind, detector.facts, detector.vlm) != (
        detection_version(preset),
        preset.kind,
        preset.facts,
        asked,
    ):
        new = set(classes_of(preset)) - set(classes_of(detector))
        connection = detector.vlm[0].connection if detector.vlm else None
        brought = tuple(
            changed(question, connection=connection)
            for question in preset.vlm
            if new.intersection(question.classes)
        )
        detector = from_preset(
            Choice(followed.id, followed.mode),
            preset,
            detector,
            name=called(detector),
            cameras=detector.cameras,
            exporters=written(detector.exporters),
            questions=(*asked, *brought),
        )
    return look_as_preset(detector, presets)


# ---- kinds of individuals ---------------------------------------------------------------


def brought_detector(settings: Settings, kind: str) -> str | None:
    """The detector that an identity preset brought to follow this kind."""
    followed = settings.individuals.get(kind)
    id = followed and followed.preset and followed.preset.detector
    return id if id in settings.detectors else None


def brought_for(settings: Settings, detector: str) -> str | None:
    """The kind an identity preset brought this detector for."""
    return next(
        (k for k in settings.individuals if brought_detector(settings, k) == detector),
        None,
    )


def stop_following(settings: Settings, kind: str) -> Settings:
    brought = brought_detector(settings, kind)
    return settings.having(
        individuals=without(settings.individuals, [kind]),
        detectors=without(settings.detectors, [brought] if brought else []),
    )


def follow_kind(
    settings: Settings,
    choice: Choice,
    preset: IdentityPreset,
    watched: Watched | None = None,
) -> Settings:
    """Follows a kind as the preset does. The detector that the preset brings
    watches these cameras, or stays on those it has. The places and readers of
    each camera are the installation's and stay."""
    present = brought_detector(settings, preset.kind)
    if watched is None:
        watched = settings.detectors[present].cameras if present else {}
    others = without(settings.detectors, [present] if present else [])
    detectors, brought = others, None
    if preset.detector:
        if not watched:
            raise Problem("choose_a_camera")
        brought = present or new_id("detector", others)
        name = unique_name(name_of(choice.id), {called(d) for d in others.values()})
        detectors = {
            **others,
            brought: DetectorConfig.model_validate(
                {
                    **written(preset.detector),
                    "exporters": delivering(preset.detector),
                    "name": called(settings.detectors[present]) if present else name,
                    "cameras": {id: written(c) for id, c in watched.items()},
                }
            ),
        }
    followed = IdentityPresetConfig(
        id=choice.id,
        **({"mode": choice.mode} if choice.mode else {}),
        version=preset.version,
        auto_update=choice.auto_update,
        detector=brought,
    )
    individuals = changed(preset.individuals, preset=followed)
    return settings.having(
        detectors=detectors,
        individuals={**settings.individuals, preset.kind: individuals},
    )


def as_followed(
    settings: Settings, preset: IdentityPreset, file: str
) -> IdentityPreset:
    """The preset with the settings that who follows it has now: what stays
    when its newer ones are not to be taken."""
    present = settings.individuals.get(preset.kind)
    if not present or _file(present.preset) != file:
        return preset
    brought = brought_detector(settings, preset.kind)
    detector = None
    if brought:
        detector = PresetDetector.model_validate(
            {"kind": preset.kind, **detection_of(settings.detectors[brought])}
        )
    given = {k: v for k, v in written(present).items() if k != "preset"}
    return IdentityPreset(
        preset.kind, IndividualsConfig.model_validate(given), detector
    )


# ---- all settings -----------------------------------------------------------------------


def follow(
    settings: Settings, detectors: DetectorPresets, identities: IdentityPresets
) -> Settings:
    """Moves everything that follows a preset on to what it gives now."""
    moved = {id: _moved_on(d, detectors) for id, d in settings.detectors.items()}
    if any(moved[id] is not d for id, d in settings.detectors.items()):
        settings = settings.having(detectors=moved)
    for individuals in settings.individuals.values():
        followed = individuals.preset
        preset = identities.get(_file(followed) or "")
        if (
            followed
            and followed.auto_update
            and preset
            and preset.version != followed.version
        ):
            choice = Choice(followed.id, followed.mode)
            settings = follow_kind(settings, choice, preset)
    return settings


def without_gone_modes(settings: Settings, identities: IdentityPresets) -> Settings:
    """Whoever followed a mode of an identity preset that is gone follows the
    preset itself, so its newer settings are for them too."""
    individuals = {
        kind: changed(i, preset=i.preset and _there_still(i.preset, identities))
        for kind, i in settings.individuals.items()
    }
    return settings.having(individuals=individuals)


def newer(
    settings: Settings, detectors: DetectorPresets, identities: IdentityPresets
) -> tuple[DetectorPresets, IdentityPresets]:
    """Those of these presets that would move something on."""
    return (
        {
            f: p
            for f, p in detectors.items()
            if follow(settings, {f: p}, {}) != settings
        },
        {
            f: p
            for f, p in identities.items()
            if follow(settings, {}, {f: p}) != settings
        },
    )


def let_go(settings: Settings) -> Settings:
    """What was changed outside the app no longer follows its preset."""
    detectors = {
        id: changed(d, preset=None)
        if d.preset and d.preset.version != detection_version(d)
        else d
        for id, d in settings.detectors.items()
    }
    individuals = {}
    for kind, followed in settings.individuals.items():
        brought = brought_detector(settings, kind)
        detector = settings.detectors[brought] if brought else None
        differs = followed.preset and followed.preset.version != identity_version(
            followed, detector
        )
        individuals[kind] = changed(followed, preset=None) if differs else followed
    return settings.having(detectors=detectors, individuals=individuals)


def refitted(saved: object, identities: IdentityPresets) -> Settings | None:
    """Settings that cannot be read, with each kind of individual as the preset
    it follows has that now: a newer version may ask for other numbers than the
    one that saved them. None when that does not help."""
    if not isinstance(saved, dict) or not isinstance(saved.get("individuals"), dict):
        return None
    individuals: Json = dict(saved["individuals"])
    refit: dict[str, tuple[Choice, IdentityPreset]] = {}
    for kind, values in individuals.items():
        try:
            followed = IdentityPresetConfig.model_validate(values["preset"])
        except (KeyError, TypeError, ValueError):
            continue
        followed = _there_still(followed, identities)
        preset = identities.get(_file(followed) or "")
        if preset and preset.kind == kind:
            individuals[kind] = {
                **written(preset.individuals),
                "preset": written(followed),
            }
            choice = Choice(followed.id, followed.mode, followed.auto_update)
            refit[kind] = choice, preset
    if not refit:
        return None
    try:
        settings = read({**saved, "individuals": individuals})
        for choice, preset in refit.values():
            settings = follow_kind(settings, choice, preset)
        return settings
    except Problem:
        return None
