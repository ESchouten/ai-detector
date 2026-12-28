"""Settings that follow a preset: made from it, and moved on with it but for
what a person changed of them."""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass

from pydantic import ValidationError

from aidetector.configuration.common import PresetConfig
from aidetector.configuration.detectors import (
    DetectorConfig,
    DetectorPresetConfig,
    TelegramConfig,
    VLMConfig,
    WatchedConfig,
)
from aidetector.configuration.individuals import (
    IdentityPresetConfig,
    IndividualsConfig,
)
from aidetector.server.problems import Problem
from aidetector.server.settings.layers import (
    as_given,
    changed_names,
    originals,
    with_changes,
    without_names,
)
from aidetector.server.settings.model import (
    Json,
    Settings,
    called,
    changed,
    faults,
    new_id,
    read,
    unique_name,
    version,
    without,
    written,
)
from aidetector.server.settings.presets import (
    DETECTION,
    IdentityPreset,
    PresetDetector,
    classes_of,
    detection_of,
    detection_version,
    identity_version,
    in_mode,
    name_of,
)

logger = logging.getLogger(__name__)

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


def _still_off(
    present: DetectorConfig,
    preset: PresetDetector,
    known: Collection[str],
    classes: tuple[str, ...],
) -> tuple[str, ...]:
    """Which of these classes a detector does not look for with the settings of
    this preset: of those it had `known`, the ones it did not look for before.
    Any other begins as the preset has it."""
    off = tuple(
        name
        for name in classes
        if name in (present if name in known else preset).classes_off
    )
    return off if len(off) < len(classes) else preset.classes_off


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
) -> DetectorConfig:
    """The detector a preset makes with what a person chose, or `present` with
    its settings."""
    off = preset.classes_off
    if present:
        off = _still_off(present, preset, classes_of(present), classes_of(preset))
    return DetectorConfig.model_validate(
        {
            **written(preset),
            "name": name,
            "cameras": {id: written(watched) for id, watched in cameras.items()},
            "classes_off": off,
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
    """The detector with its alerts as the preset it follows wants them, but
    for what was changed of that in an alert. One of which nothing but the
    recipient was set is new."""
    followed, alerts = detector.preset, detector.exporters.telegram
    preset = presets.get(_file(followed) or "")
    if not followed or not preset or not alerts:
        return detector
    look = preset.exporters.telegram
    given, newer = followed.telegram, written(look) if look else {}
    if not given and not newer:
        return detector

    def looking(alert: TelegramConfig) -> TelegramConfig:
        own = written(alert)
        to = {"recipient": own.pop("recipient")}
        now = with_changes(newer, given, own) if given and own else own | newer
        return TelegramConfig.model_validate(to | now)

    exporters = changed(detector.exporters, telegram=tuple(map(looking, alerts)))
    return changed(
        detector, exporters=exporters, preset=changed(followed, telegram=newer)
    )


def _moved_on(detector: DetectorConfig, presets: DetectorPresets) -> DetectorConfig:
    """The detector with what its preset gives now, unless a person switched
    that off. What a person chose or changed stays, but a class that the preset
    no longer names goes with all that was set for it: its model may not have
    it. A class that is new to it brings its question; nothing is asked any
    more once the preset asks nothing. The same one when nothing is newer."""
    followed = detector.preset
    preset = presets.get(_file(followed) or "")
    if not followed or not preset or not followed.auto_update:
        return detector
    given, newer = _given(detector), detection_of(preset)
    gone = tuple(name for name in _named(given) if name not in _named(newer))
    settings = with_changes(newer, given, detection_of(detector))
    settings = without_names(settings, gone)
    try:
        moved = _detecting(detector, settings)
    except ValidationError as error:
        # Such as a class that the preset now follows and a person left out.
        logger.warning("%s keeps its settings: %s", called(detector), faults(error))
        return detector
    known = {*_named(given), *classes_of(detector)}
    classes = classes_of(moved) or classes_of(preset)
    off = detector.classes_off
    if classes:
        off = _still_off(detector, preset, known, classes)
    new = set(classes_of(preset)) - known
    connection = detector.vlm[0].connection if detector.vlm else None
    brought = tuple(
        changed(question, connection=connection)
        for question in preset.vlm
        if new.intersection(question.classes)
    )
    moved = changed(
        moved,
        kind=preset.kind,
        facts=preset.facts,
        classes_off=off,
        vlm=(*detector.vlm, *brought) if preset.vlm else (),
        preset=_noting(followed, newer, settings),
    )
    moved = look_as_preset(moved, presets)
    return detector if moved == detector else moved


# ---- what a person changed of it ----------------------------------------------------------


def _given(detector: DetectorConfig) -> Json:
    """The detection settings as its preset gave them, as far as was noted."""
    original = detector.preset.original if detector.preset else {}
    return as_given(detection_of(detector), original)


def _noting(
    followed: DetectorPresetConfig, given: Json, own: Json
) -> DetectorPresetConfig:
    """Follows a preset that gave these settings, of which the detector now has
    its own."""
    return changed(followed, version=version(given), original=originals(given, own))


def changes_of(detector: DetectorConfig) -> list[str]:
    """The settings that a person changed of those that its preset gave."""
    if not (followed := detector.preset):
        return []
    alerts = [written(alert) for alert in detector.exporters.telegram]
    return [
        *changed_names(detection_of(detector), followed.original),
        *(
            name
            for name, given in followed.telegram.items()
            if any(len(alert) > 1 and alert.get(name) != given for alert in alerts)
        ),
    ]


def without_changes(detector: DetectorConfig) -> DetectorConfig:
    """The detector with the settings that its preset gave, also in its alerts."""
    if not (followed := detector.preset):
        return detector
    alerts = tuple(
        TelegramConfig.model_validate(written(alert) | followed.telegram)
        for alert in detector.exporters.telegram
    )
    return changed(
        _detecting(detector, _given(detector)),
        exporters=changed(detector.exporters, telegram=alerts),
        preset=changed(followed, original={}),
    )


def _detecting(detector: DetectorConfig, settings: Json) -> DetectorConfig:
    """The detector with other detection settings."""
    others = {k: v for k, v in written(detector).items() if k not in DETECTION}
    return DetectorConfig.model_validate(others | settings)


def _noted(detector: DetectorConfig, before: DetectorConfig | None) -> DetectorConfig:
    """The detector with a note of what was changed of what its preset gave.
    That is in the detector itself, or in what it was `before`."""
    if not (followed := detector.preset):
        return detector
    own = detection_of(detector)
    known = (_given(each) for each in (detector, before) if each)
    given = next((g for g in known if version(g) == followed.version), None)
    if given is None or _model(given) != _model(own):
        return changed(detector, preset=None)
    return changed(detector, preset=_noting(followed, given, own))


def _model(detection: Json) -> str | None:
    return (detection.get("yolo") or {}).get("model")


def _named(detection: Json) -> list[str]:
    """The classes that settings name, of the detector's own model and of the
    one that looks in its boxes."""
    yolo = detection.get("yolo") or {}
    asked = (yolo.get("confidence"), (yolo.get("contains") or {}).get("confidence"))
    return [name for each in asked if isinstance(each, dict) for name in each]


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


def note_changes(settings: Settings, before: Settings | None = None) -> Settings:
    """Notes what was changed of the settings that a preset gave a detector,
    which it keeps when the preset moves on. What that gave is known from the
    detector itself or, when it was changed since, from the settings `before`.
    A detector for which neither tells it follows no preset any more, and nor
    do one with another model and a kind of which any setting was changed."""
    known = before.detectors if before else {}
    detectors = {id: _noted(d, known.get(id)) for id, d in settings.detectors.items()}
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
