"""The kinds of individuals the server knows something of, by their IDs in the
settings. Every kind can be followed; one that is not here only has nothing of
its own. How a kind is spoken of is the app's."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Task:
    """Something setup offers to do on a camera, as a preset sets it."""

    id: str
    preset: str
    """A detector preset, or an identity preset when it is to recognise them."""
    identity: bool = False


@dataclass(frozen=True)
class Fact:
    """What can be known of an individual, as an outside system tells it."""

    id: str
    type: Literal["text", "number", "date", "choice"]
    unit: Literal["day"] | None = None
    choices: tuple[str, ...] = ()


@dataclass(frozen=True)
class Kind:
    presets: tuple[str, ...]
    """The detector presets that are about them."""
    tasks: tuple[Task, ...]
    facts: tuple[Fact, ...] = ()


KINDS: dict[str, Kind] = {
    "cow": Kind(
        presets=("cow-catcher", "calving-catcher", "calving-catcher-tailup"),
        tasks=(
            Task("heat", "cow-catcher"),
            Task("calving", "calving-catcher"),
            Task("recognise", "cow", identity=True),
        ),
        facts=(
            Fact("name", "text"),
            Fact("group", "text"),
            Fact("lactation", "number"),
            Fact("calvingDate", "date"),
            Fact("daysInMilk", "number", "day"),
            Fact(
                "reproduction",
                "choice",
                choices=("open", "inseminated", "pregnant", "doNotBreed"),
            ),
            Fact("daysSinceHeat", "number", "day"),
            Fact("daysSinceInsemination", "number", "day"),
            Fact("inseminationsThisLactation", "number"),
            Fact("expectedCalving", "date"),
            Fact("dryOffDate", "date"),
            Fact("birthDate", "date"),
            Fact("lifeNumber", "text"),
        ),
    )
}


def kind_of_preset(preset: str) -> str | None:
    """The kind a detector preset is about, also in one of its modes; none
    for a general one."""
    for kind, known in KINDS.items():
        if any(preset == id or preset.startswith(f"{id}.") for id in known.presets):
            return kind
    return None
