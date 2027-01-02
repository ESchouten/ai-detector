"""Settings laid over others: the file of a mode over that of its preset, and
what a person changed over what a preset gives."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from aidetector.server.settings.model import Json

_NOTHING = object()
"""Where settings do not have what others have."""


def laid_over(given: Any, change: Any) -> Any:
    """What is given, with a change that says only what is different."""
    if not (isinstance(given, dict) and isinstance(change, dict)):
        return change
    return given | {k: laid_over(given.get(k), v) for k, v in change.items()}


def originals(given: Json, own: Json) -> Json:
    """What was given for each setting that a person changed since, and None
    where nothing was."""
    found: Json = {}
    for key in given | own:
        before, now = given.get(key, _NOTHING), own.get(key, _NOTHING)
        if before == now:
            continue
        if isinstance(before, dict) and isinstance(now, dict):
            found[key] = originals(before, now)
        else:
            found[key] = None if before is _NOTHING else before
    return found


def as_given(own: Json, original: Json) -> Json:
    """The settings as they were given, from what a person made of them and
    the `originals`."""
    given = dict(own)
    for key, before in original.items():
        now = own.get(key)
        if before is None:
            given.pop(key, None)
        elif isinstance(before, dict) and isinstance(now, dict):
            given[key] = as_given(now, before)
        else:
            given[key] = before
    return given


def changed_names(own: Json, original: Json) -> Iterator[str]:
    """What the changed settings are called, such as `yolo.confidence`."""
    for key, before in original.items():
        now = own.get(key)
        if isinstance(before, dict) and isinstance(now, dict):
            yield from (f"{key}.{name}" for name in changed_names(now, before))
        else:
            yield key


def with_changes(newer: Any, given: Any, own: Any) -> Any:
    """Newer settings with what a person had changed of those `given` before.
    A change within settings that are no longer there goes with them."""
    if own == given:
        return newer
    if not (isinstance(own, dict) and isinstance(given, dict)):
        return own
    if not isinstance(newer, dict):
        return newer
    each = {
        key: with_changes(*(s.get(key, _NOTHING) for s in (newer, given, own)))
        for key in newer | own
    }
    return {key: value for key, value in each.items() if value is not _NOTHING}


def without_names(settings: Any, names: tuple[str, ...]) -> Any:
    """Settings without these names, as a key or in a list."""
    if isinstance(settings, dict):
        return {
            k: without_names(v, names) for k, v in settings.items() if k not in names
        }
    if isinstance(settings, list):
        return [without_names(item, names) for item in settings if item not in names]
    return settings
