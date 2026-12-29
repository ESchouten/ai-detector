"""Changes to the detectors."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from aidetector.configuration.detectors import (
    DetectorConfig,
    TelegramConfig,
    WatchedConfig,
)
from aidetector.server.problems import Problem, gone
from aidetector.server.settings.cameras import camera
from aidetector.server.settings.following import (
    Choice,
    asked_through,
    brought_for,
    delivering,
    from_preset,
    look_as_preset,
    without_changes,
)
from aidetector.server.settings.model import (
    Settings,
    called,
    changed,
    new_id,
    unique_name,
    without,
    written,
)
from aidetector.server.settings.presets import PresetDetector, classes_of


@dataclass(frozen=True)
class Chosen:
    """What a person chooses for a detector. Everything else is its preset's."""

    name: str
    preset: Choice | None
    """None for one with settings of its own, which stay as they are."""
    cameras: Mapping[str, WatchedConfig]
    recipients: Sequence[str] = ()
    alarm: bool = False
    app: bool = False
    connection: str | None = None
    """The AI connection its question is asked through; none to not ask it."""
    classes_off: Collection[str] | None = None
    """What it does not look for; None for what its preset leaves out, or what
    it did not look for before."""
    undo_changes: bool = False
    """What was changed of the settings that its preset gave goes back to those."""


def detector(settings: Settings, id: str) -> DetectorConfig:
    if id not in settings.detectors:
        raise gone("detector_gone")
    return settings.detectors[id]


def free_name(settings: Settings, name: str) -> str:
    """The name for a new detector, with a number when another has it."""
    return unique_name(name, {called(d) for d in settings.detectors.values()})


def _editable(settings: Settings, id: str) -> DetectorConfig:
    found = detector(settings, id)
    if brought_for(settings, id):
        raise Problem("detector_of_identities", status=409)
    return found


def alerts(detector: DetectorConfig, recipient: str) -> bool:
    return any(alert.recipient == recipient for alert in detector.exporters.telegram)


def alerting(detector: DetectorConfig, recipients: Sequence[str]) -> DetectorConfig:
    """The detector that alerts these recipients; each kept one as it did."""
    before = {alert.recipient: written(alert) for alert in detector.exporters.telegram}
    telegram = tuple(
        TelegramConfig.model_validate(before.get(id, {"recipient": id}))
        for id in recipients
    )
    exporters = changed(detector.exporters, telegram=telegram)
    return changed(detector, exporters=exporters)


def telling(detector: DetectorConfig, **phones: bool) -> DetectorConfig:
    """The detector that rings the `alarm` or alerts the `app`, or does not."""
    exporters = changed(detector.exporters, **phones)
    return changed(detector, exporters=exporters)


def _made(
    chosen: Chosen, preset: PresetDetector, present: DetectorConfig | None, name: str
) -> DetectorConfig:
    assert chosen.preset
    exporters = delivering(preset)
    if present:
        # A person may have set up webhooks; its recordings go where the preset says.
        exporters["webhook"] = [written(w) for w in present.exporters.webhook]
    return from_preset(
        chosen.preset,
        preset,
        present,
        name=name,
        cameras=chosen.cameras,
        exporters=exporters,
    )


def _without(detector: DetectorConfig, off: Collection[str] | None) -> DetectorConfig:
    """The detector that looks for all of its classes but these, where there is
    something to choose; None leaves that as it is."""
    classes = classes_of(detector)
    if off is None or not classes:
        return detector
    left_out = tuple(name for name in classes if name in off)
    if left_out == classes:
        raise Problem("choose_what_to_look_for")
    return changed(detector, classes_off=left_out)


def _follows(detector: DetectorConfig, choice: Choice) -> bool:
    followed = detector.preset
    return followed is not None and (followed.id, followed.mode) == (
        choice.id,
        choice.mode,
    )


def save_detector(
    settings: Settings,
    id: str | None,
    chosen: Chosen,
    presets: Mapping[str, PresetDetector],
) -> tuple[Settings, str]:
    present = _editable(settings, id) if id is not None else None
    for watched in chosen.cameras:
        camera(settings, watched)
    if not chosen.cameras:
        raise Problem("choose_a_camera")
    taken = {called(d) for other, d in settings.detectors.items() if other != id}
    name = chosen.name
    if not name:
        raise Problem("name_needed")
    if name in taken:
        raise Problem("detector_name_taken", status=409)
    choice = chosen.preset
    if choice and not (present and _follows(present, choice)):
        if choice.file not in presets:
            raise Problem("preset_gone", status=404)
        saved = _made(chosen, presets[choice.file], present, name)
    elif present:
        saved = present
    else:
        raise Problem("choose_a_preset")
    changes: dict[str, object] = {
        "name": name,
        "cameras": dict(chosen.cameras),
        "vlm": asked_through(saved.vlm, chosen.connection),
    }
    if choice and saved.preset:
        changes["preset"] = changed(saved.preset, auto_update=choice.auto_update)
    saved = _without(changed(saved, **changes), chosen.classes_off)
    if chosen.undo_changes:
        saved = without_changes(saved)
    saved = alerting(saved, chosen.recipients)
    saved = telling(saved, alarm=chosen.alarm, app=chosen.app)
    id = id or new_id("detector", settings.detectors)
    detectors = {**settings.detectors, id: look_as_preset(saved, presets)}
    return settings.having(detectors=detectors), id


def remove_detector(settings: Settings, id: str) -> Settings:
    _editable(settings, id)
    return settings.having(detectors=without(settings.detectors, [id]))


# ---- what setup asks: on which cameras to do what a preset is for -----------------------


def _doing(settings: Settings, preset: str) -> dict[str, DetectorConfig]:
    return {
        id: detector
        for id, detector in settings.detectors.items()
        if detector.preset and detector.preset.id == preset
    }


def cameras_detecting(settings: Settings, preset: str) -> list[str]:
    doing = _doing(settings, preset).values()
    return list(dict.fromkeys(id for detector in doing for id in detector.cameras))


def detect_on(
    settings: Settings,
    id: str,
    preset: PresetDetector,
    chosen: Sequence[str],
    name: str,
    app: bool,
) -> Settings:
    """Detects what a preset is for on these cameras and no others. A detector
    left without cameras goes; one that is needed gets this name and alerts
    everyone there is, in the `app` too when a phone takes alerts there."""
    for camera_id in chosen:
        camera(settings, camera_id)
    present = cameras_detecting(settings, id)
    added = [camera_id for camera_id in chosen if camera_id not in present]
    detectors = dict(settings.detectors)
    for detector_id, detector in _doing(settings, id).items():
        # The first detector takes all that are added.
        cameras = {k: v for k, v in detector.cameras.items() if k in chosen} | {
            camera_id: WatchedConfig() for camera_id in added
        }
        added = []
        if cameras:
            detectors[detector_id] = changed(detector, cameras=cameras)
        else:
            del detectors[detector_id]
    settings = settings.having(detectors=detectors)
    if not added:
        return settings
    connections = list(settings.ai_connections)
    new = Chosen(
        name=free_name(settings, name),
        preset=Choice(id),
        cameras={camera_id: WatchedConfig() for camera_id in added},
        recipients=list(settings.recipients),
        alarm=settings.alarm is not None,
        app=app,
        connection=connections[0] if len(connections) == 1 else None,
    )
    return save_detector(settings, None, new, {id: preset})[0]
