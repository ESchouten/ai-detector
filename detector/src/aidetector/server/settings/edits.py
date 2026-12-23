"""The changes people make to the settings, as plain functions on them in
memory: they load nothing and start nothing. The store runs them one at a
time and saves what they leave."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit, urlunsplit

from aidetector.server.problems import Problem, gone
from aidetector.server.settings.form import (
    Json,
    camera_id,
    complete_detector,
    followed_cameras,
    new_id,
    normalized,
    unique_name,
)
from aidetector.server.settings.presets import (
    DetectorPreset,
    IdentityPreset,
    apply_identity,
    followed_kind,
    from_preset,
    identity_detector,
    turn_off_identity,
    with_preset_telegram,
)

# ---- cameras --------------------------------------------------------------------------


def saved_camera(settings: Json, id: str) -> Json:
    if id not in settings["cameras"]:
        raise gone("camera")
    return settings["cameras"][id]


def moved_source(value: str, host: str) -> str:
    """A camera address or stream at another host, with port, path and login kept."""
    parts = urlsplit(value)
    login, at, place = parts.netloc.rpartition("@")
    port = place.rsplit(":", 1)[1] if ":" in place.lstrip("[").split("]")[-1] else None
    netloc = f"{login}{at}{host}{f':{port}' if port else ''}"
    return urlunsplit(parts._replace(netloc=netloc))


def _without_login(source: str) -> str:
    parts = urlsplit(source)
    return urlunsplit(parts._replace(netloc=parts.netloc.rpartition("@")[2]))


def save_camera(
    settings: Json,
    id: str | None,
    name: str,
    source: str,
    onvif: Json | None | Any = ...,
) -> str:
    """Adds a camera or changes one; its ID, detectors and alerts stay.
    `onvif` None forgets where it answers ONVIF, left out keeps it."""
    previous = saved_camera(settings, id) if id is not None else None
    others = [camera for key, camera in settings["cameras"].items() if key != id]
    if any(camera["source"] == source for camera in others):
        raise Problem("camera_saved_already", status=409)
    if any(camera.get("name") == name for camera in others):
        raise Problem("camera_name_taken", status=409)
    camera = {**(previous or {}), "name": name, "source": source}
    # Another address can be another camera: what was found out at the old one no longer holds.
    if not previous or previous["source"] != source:
        camera.pop("device", None)
        camera.pop("onvif", None)
    if onvif is None:
        camera.pop("onvif", None)
    elif onvif is not ...:
        camera["onvif"] = onvif
    id = id or camera_id(source, settings["cameras"])
    settings["cameras"][id] = camera
    return id


def remove_camera(settings: Json, id: str) -> None:
    """Removes a camera, with the detectors that watched no other."""
    saved_camera(settings, id)
    del settings["cameras"][id]
    for detector_id, detector in list(settings["detectors"].items()):
        detector["cameras"].pop(id, None)
        if detector["cameras"]:
            continue
        if kind := followed_kind(settings, detector_id):
            turn_off_identity(settings, kind)
        else:
            settings["detectors"].pop(detector_id, None)


def remember_device(settings: Json, id: str, source: str, device: Json) -> None:
    """Notes what tells a camera apart, unless its address changed meanwhile."""
    camera = settings["cameras"].get(id)
    if camera and camera["source"] == source:
        camera["device"] = device


def relocate_cameras(
    settings: Json, moves: list[tuple[str, str, str]]
) -> list[tuple[str, str, str]]:
    """Follows cameras to where they were found, `(id, source, host)` each.
    Gives the moves made: not of a camera changed or removed meanwhile, or one
    that would take the address of another saved camera."""
    made = []
    for id, source, host in moves:
        camera = settings["cameras"].get(id)
        moved = moved_source(source, host)
        if not camera or camera["source"] != source:
            continue
        if any(
            _without_login(other["source"]) == _without_login(moved)
            for other in settings["cameras"].values()
        ):
            continue
        camera["source"] = moved
        if camera.get("onvif"):
            camera["onvif"]["address"] = moved_source(camera["onvif"]["address"], host)
        made.append((id, source, host))
    return made


# ---- detectors --------------------------------------------------------------------------


def _editable_detector(settings: Json, id: str) -> None:
    if id not in settings["detectors"]:
        raise gone("detector")
    if followed_kind(settings, id):
        raise Problem("detector_of_identities", status=409)


def checked_detector(detector: Any) -> Json:
    """A detector as a person made it, checked as part of settings that have
    everything it uses."""
    if not isinstance(detector, dict):
        raise Problem("invalid_settings", detail="detector: not an object")
    probe = complete_detector(detector)
    cameras = {camera: {"source": f"{camera}.mp4"} for camera in probe["cameras"]}
    recipients = {
        alert.get("recipient", ""): {"token": "t", "chat": "c"}
        for alert in probe["exporters"]["telegram"]
    }
    connections = {
        q["connection"]: {"model": "m"} for q in probe["vlm"] if q.get("connection")
    }
    normalized(
        {
            "cameras": cameras,
            "detectors": {"detector": probe},
            "recipients": recipients,
            "ai_connections": connections,
            **({"alarm": {"topic": "t"}} if probe["exporters"]["alarm"] else {}),
        }
    )
    return probe


def save_detector(
    settings: Json, id: str | None, detector: Any, presets: list[DetectorPreset]
) -> str:
    """`presets` give the Telegram settings of a detector that follows one."""
    chosen = checked_detector(detector)
    if id is not None:
        _editable_detector(settings, id)
    id = id or new_id("detector", settings["detectors"])
    if any(
        other != id and d["name"] == chosen["name"]
        for other, d in settings["detectors"].items()
    ):
        raise Problem("detector_name_taken", status=409)
    settings["detectors"][id] = with_preset_telegram(chosen, presets)
    return id


def delete_detector(settings: Json, id: str) -> None:
    _editable_detector(settings, id)
    del settings["detectors"][id]


def new_detector() -> Json:
    return {
        "name": "",
        "cameras": {},
        "detection": {},
        "vlm": [],
        "exporters": {"disk": [{}], "telegram": [], "webhook": [], "alarm": False},
    }


def ask_through(detector: Json, connection: str) -> Json:
    """The detector's first question asked through this connection."""
    if not detector["vlm"]:
        return detector
    first, *others = detector["vlm"]
    return {**detector, "vlm": [{**first, "connection": connection}, *others]}


def choose_preset(
    preset: Json, detector: Json, added: bool, names: list[str], preset_name: str | None
) -> Json:
    """The detector after choosing a preset: the preset's settings and question
    and, unless a person typed another, its name; cameras and alerts stay."""
    chosen = {
        **preset,
        "name": detector["name"]
        or (unique_name(preset_name, names) if preset_name else ""),
        "cameras": detector["cameras"],
        "exporters": {
            **(preset["exporters"] if added else detector["exporters"]),
            "telegram": detector["exporters"]["telegram"],
            "alarm": detector["exporters"]["alarm"],
        },
    }
    if preset.get("preset"):
        chosen["preset"] = {
            **preset["preset"],
            "auto_update": (detector.get("preset") or {}).get("auto_update", True),
        }
    connection = detector["vlm"][0].get("connection") if detector["vlm"] else None
    return ask_through(chosen, connection) if connection else chosen


def preset_name(id: str) -> str:
    """How a preset file is called until the app words it: `cow-catcher` is Cow Catcher."""
    return " ".join(
        word.capitalize() for word in id.replace("_", "-").replace(".", "-").split("-")
    )


# ---- alerts --------------------------------------------------------------------------------


def _same_chat(a: Json, b: Json | None) -> bool:
    return (
        b is not None
        and a.get("token") == b.get("token")
        and a.get("chat") == b.get("chat")
    )


def _chosen(settings: Json, ids: list[str]) -> None:
    if any(id not in settings["detectors"] for id in ids):
        raise gone("detector")


def alerts_to(detector: Json, recipient: str) -> bool:
    return any(
        alert["recipient"] == recipient for alert in detector["exporters"]["telegram"]
    )


def _stop_alerts(detector: Json, recipient: str) -> None:
    exporters = detector["exporters"]
    exporters["telegram"] = [
        alert for alert in exporters["telegram"] if alert["recipient"] != recipient
    ]


def save_recipient(
    settings: Json,
    id: str | None,
    recipient: Json,
    detectors: list[str] | None,
    received: bool,
    presets: list[DetectorPreset],
) -> str:
    """`detectors` alert this recipient from now on, or those that do now;
    `received` says a person saw the test alert arrive."""
    recipients = settings["recipients"]
    checked = normalized(
        {"cameras": {}, "detectors": {}, "recipients": {"r": recipient}}
    )["recipients"]["r"]
    checked["name"] = recipient.get("name") or checked["name"]
    if id is not None and id not in recipients:
        raise gone("recipient")
    id = id or new_id("recipient", recipients)
    if not received and not _same_chat(checked, recipients.get(id)):
        raise Problem("confirm_test_alert")
    for other, saved in recipients.items():
        if other != id and (
            saved.get("name") == checked["name"] or _same_chat(saved, checked)
        ):
            raise Problem("recipient_exists", status=409)
    recipients[id] = checked
    if detectors is None:
        return id
    _chosen(settings, detectors)
    for name, detector in settings["detectors"].items():
        if alerts_to(detector, id) == (name in detectors):
            continue
        if name in detectors:
            detector["exporters"]["telegram"].append({"recipient": id})
        else:
            _stop_alerts(detector, id)
        settings["detectors"][name] = with_preset_telegram(detector, presets)
    return id


def delete_recipient(settings: Json, id: str) -> None:
    if id not in settings["recipients"]:
        raise gone("recipient")
    del settings["recipients"][id]
    for detector in settings["detectors"].values():
        _stop_alerts(detector, id)


def save_alarm(settings: Json, topic: str, detectors: list[str]) -> None:
    """Set up the phone alarm these detectors ring, or change which do."""
    _chosen(settings, detectors)
    settings["alarm"] = {**(settings.get("alarm") or {}), "topic": topic}
    for id, detector in settings["detectors"].items():
        detector["exporters"]["alarm"] = id in detectors


def delete_alarm(settings: Json) -> None:
    settings.pop("alarm", None)
    for detector in settings["detectors"].values():
        detector["exporters"]["alarm"] = False


def save_alarm_outages(settings: Json, enabled: bool) -> None:
    if not settings.get("alarm"):
        raise Problem("alarm_not_set_up", status=409)
    settings["alarm"]["outages"] = enabled


# ---- AI connections -------------------------------------------------------------------------


def checked_connection(connection: Any) -> Json:
    if not isinstance(connection, dict):
        raise Problem("invalid_settings", detail="connection: not an object")
    checked = normalized(
        {"cameras": {}, "detectors": {}, "ai_connections": {"c": connection}}
    )
    return checked["ai_connections"]["c"] | {
        "name": connection.get("name") or "AI connection"
    }


def save_connection(settings: Json, id: str | None, connection: Any) -> str:
    chosen = checked_connection(connection)
    connections = settings["ai_connections"]
    first = not connections
    if id is not None and id not in connections:
        raise gone("connection")
    id = id or new_id("connection", connections)
    if any(
        other != id and saved.get("name") == chosen["name"]
        for other, saved in connections.items()
    ):
        raise Problem("connection_name_taken", status=409)
    connections[id] = chosen
    # Until there is one, the question a preset brings waits for it.
    if first:
        for name, detector in settings["detectors"].items():
            if not any(question.get("connection") for question in detector["vlm"]):
                settings["detectors"][name] = ask_through(detector, id)
    return id


def delete_connection(settings: Json, id: str) -> None:
    if id not in settings["ai_connections"]:
        raise gone("connection")
    if any(
        q.get("connection") == id
        for d in settings["detectors"].values()
        for q in d["vlm"]
    ):
        raise Problem("connection_in_use", status=409)
    del settings["ai_connections"][id]


# ---- what setup asks for each camera ---------------------------------------------------------


def _doing(settings: Json, preset: str) -> list[tuple[str, Json]]:
    return [
        (id, detector)
        for id, detector in settings["detectors"].items()
        if (detector.get("preset") or {}).get("id") == preset
    ]


def cameras_detecting(settings: Json, preset: str) -> list[str]:
    return [
        camera
        for _, detector in _doing(settings, preset)
        for camera in detector["cameras"]
    ]


def cameras_recognising(settings: Json, kind: str) -> list[str]:
    id = identity_detector(settings, kind)
    return list(settings["detectors"][id]["cameras"]) if id else []


def _watching(chosen: list[str], watched: Json | None = None) -> Json:
    return {camera: (watched or {}).get(camera, {}) for camera in chosen}


def detect_on(settings: Json, preset: DetectorPreset, chosen: list[str]) -> None:
    """Detects what a preset is for on these cameras and no others. A detector
    left without cameras goes; one that is needed alerts everyone there is."""
    for camera in chosen:
        saved_camera(settings, camera)
    already = cameras_detecting(settings, preset.id)
    added = [camera for camera in chosen if camera not in already]
    for id, detector in _doing(settings, preset.id):
        kept = [camera for camera in detector["cameras"] if camera in chosen]
        # The first detector takes all that are added.
        detector["cameras"] = _watching([*kept, *added], detector["cameras"])
        added = []
        if not detector["cameras"]:
            del settings["detectors"][id]
    if added:
        detector = new_detector()
        detector["cameras"] = _watching(added)
        detector["exporters"]["telegram"] = [
            {"recipient": r} for r in settings["recipients"]
        ]
        detector["exporters"]["alarm"] = bool(settings.get("alarm"))
        chosen_detector = choose_preset(
            from_preset(preset, preset.id, None),
            detector,
            added=True,
            names=[d["name"] for d in settings["detectors"].values()],
            preset_name=preset_name(preset.id),
        )
        settings["detectors"][new_id("detector", settings["detectors"])] = (
            with_preset_telegram(chosen_detector, [preset])
        )


def recognise_on(settings: Json, preset: IdentityPreset, chosen: list[str]) -> None:
    """Recognises the individuals an identity preset is for on these cameras and no others."""
    for camera in chosen:
        saved_camera(settings, camera)
    id = identity_detector(settings, preset.kind)
    if not id:
        if chosen:
            apply_identity(settings, preset, preset.id, None, watched=_watching(chosen))
    elif not chosen:
        turn_off_identity(settings, preset.kind)
    else:
        settings["detectors"][id]["cameras"] = _watching(
            chosen, settings["detectors"][id]["cameras"]
        )


# ---- places and readers ---------------------------------------------------------------------


def save_place(
    settings: Json, camera: str, place: str, exit: list[float] | str | None
) -> None:
    """Where an individual comes out of a provider's place in a camera's
    picture, `"auto"` to find it there, or None for not on this camera."""
    saved = saved_camera(settings, camera)
    marks = {**((saved.get("exits") or {}).get("agrigate") or {}), place: exit}
    marks = {name: mark for name, mark in marks.items() if mark is not None}
    saved.pop("exits", None)
    if marks:
        saved["exits"] = {"agrigate": marks}


def _reader_names(settings: Json, kind: str) -> list[str]:
    return list(((settings["individuals"].get(kind) or {}).get("readers") or {}).keys())


def reader_cameras(settings: Json, kind: str) -> list[str] | None:
    """The followed cameras every reader of a kind reads, or None without a reader."""
    names = _reader_names(settings, kind)
    if not names:
        return None
    return [
        id
        for id in sorted(followed_cameras(settings, kind))
        if all(name in (settings["cameras"][id].get("readers") or []) for name in names)
    ]


def choose_reader_cameras(settings: Json, kind: str, chosen: list[str]) -> None:
    """Every reader of a kind reads these cameras, of those followed, and no other."""
    for id in chosen:
        saved_camera(settings, id)
    readers = _reader_names(settings, kind)
    if not readers:
        raise Problem("no_reader", status=409)
    followed = followed_cameras(settings, kind)
    for id, camera in settings["cameras"].items():
        others = [name for name in camera.get("readers") or [] if name not in readers]
        if id in chosen and id in followed:
            camera["readers"] = [*others, *readers]
        elif others:
            camera["readers"] = others
        else:
            camera.pop("readers", None)


def save_identity(
    settings: Json,
    preset: IdentityPreset,
    id: str,
    mode: str | None,
    watched: Json | None,
    auto_update: bool,
) -> None:
    for camera in watched or {}:
        saved_camera(settings, camera)
    apply_identity(settings, preset, id, mode, auto_update, watched)
