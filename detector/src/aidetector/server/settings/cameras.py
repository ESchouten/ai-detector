"""Changes to the cameras."""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

from aidetector.configuration.settings import CameraConfig, DeviceConfig, OnvifConfig
from aidetector.server.problems import Problem, gone
from aidetector.server.settings.following import brought_for, stop_following
from aidetector.server.settings.model import (
    Settings,
    called,
    camera_id,
    changed,
    without,
)


def camera(settings: Settings, id: str) -> CameraConfig:
    if id not in settings.cameras:
        raise gone("camera_gone")
    return settings.cameras[id]


def _with(settings: Settings, id: str, saved: CameraConfig) -> Settings:
    return settings.having(cameras={**settings.cameras, id: saved})


def save_camera(
    settings: Settings,
    id: str | None,
    name: str,
    source: str,
    onvif: OnvifConfig | None = None,
) -> tuple[Settings, str]:
    """Adds a camera or changes one, which keeps its ID, detectors and marks.
    `onvif` is where it answers ONVIF, if it was found so."""
    present = camera(settings, id) if id is not None else None
    others = [other for key, other in settings.cameras.items() if key != id]
    if any(other.source == source for other in others):
        raise Problem("camera_saved_already", status=409)
    if name in map(called, others):
        raise Problem("camera_name_taken", status=409)
    id = id or camera_id(source, settings.cameras)
    if not present:
        saved = CameraConfig(name=name, source=source)
    elif present.source == source:
        saved = changed(present, name=name)
    else:
        # Another address can be another camera: what was found at the old one is no longer known.
        saved = changed(present, name=name, source=source, device=None)
    return _with(settings, id, changed(saved, onvif=onvif)), id


def remove_camera(settings: Settings, id: str) -> Settings:
    """Removes a camera, with the detectors that watched no other."""
    camera(settings, id)
    for name, detector in settings.detectors.items():
        if set(detector.cameras) == {id} and (kind := brought_for(settings, name)):
            settings = stop_following(settings, kind)
    detectors = {
        name: changed(detector, cameras=watched)
        for name, detector in settings.detectors.items()
        if (watched := without(detector.cameras, [id]))
    }
    return settings.having(cameras=without(settings.cameras, [id]), detectors=detectors)


# ---- cameras that move ------------------------------------------------------------------


@dataclass(frozen=True)
class Move:
    camera: str
    source: str
    """The address it had when it was looked for."""
    host: str
    """Where it is now."""


def at_host(address: str, host: str) -> str:
    """The address at another host, with its login, port and path."""
    parts = urlsplit(address)
    login, at, _ = parts.netloc.rpartition("@")
    port = f":{parts.port}" if parts.port else ""
    return urlunsplit(parts._replace(netloc=f"{login}{at}{host}{port}"))


def _without_login(address: str) -> str:
    parts = urlsplit(address)
    return urlunsplit(parts._replace(netloc=parts.netloc.rpartition("@")[2]))


def move(settings: Settings, moves: list[Move]) -> tuple[Settings, list[Move]]:
    """Follows cameras to where they were found, and says which: not one that
    was changed or removed meanwhile, or that would get the address of another."""
    made = []
    for found in moves:
        saved = settings.cameras.get(found.camera)
        source = at_host(found.source, found.host)
        taken = {_without_login(other.source) for other in settings.cameras.values()}
        if not saved or saved.source != found.source or _without_login(source) in taken:
            continue
        onvif = saved.onvif and changed(
            saved.onvif, address=at_host(saved.onvif.address, found.host)
        )
        moved = changed(saved, source=source, onvif=onvif)
        settings = _with(settings, found.camera, moved)
        made.append(found)
    return settings, made


def remember_device(
    settings: Settings, id: str, source: str, device: DeviceConfig
) -> Settings:
    """Notes what tells a camera apart, unless its address changed meanwhile."""
    saved = settings.cameras.get(id)
    if not saved or saved.source != source:
        return settings
    return _with(settings, id, changed(saved, device=device))
