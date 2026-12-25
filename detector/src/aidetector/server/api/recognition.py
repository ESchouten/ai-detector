"""How individuals are followed and recognised, and Agrigate, which knows who
is at the milking robots."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

from aidetector.configuration.common import Point
from aidetector.configuration.detectors import WatchedConfig
from aidetector.configuration.services import AgrigateConfig, ProvidersConfig
from aidetector.contract.individuals import Tally
from aidetector.server.api.common import Server
from aidetector.server.api.snapshot import Changed, Edit, PresetChoice
from aidetector.server.individuals import KindFolder
from aidetector.server.problems import gone
from aidetector.server.providers.agrigate import Agrigate, Found, find_agrigate
from aidetector.server.providers.provider import (
    Place,
    Trouble,
    Unanswered,
    Upstream,
    Visitor,
)
from aidetector.server.settings.following import stop_following
from aidetector.server.settings.kinds import Teller
from aidetector.server.settings.model import Settings
from aidetector.server.settings.presets import identity_models
from aidetector.server.settings.recognition import mark_place, read_on, save_following

router = APIRouter()


# ---- following a kind -------------------------------------------------------------------


class RecognitionChange(BaseModel):
    preset: PresetChoice
    cameras: dict[str, WatchedConfig] | None = None
    """Those its detector watches; None leaves them, or for one that brings none."""


@router.put("/recognition")
async def recognise(body: RecognitionChange, edit: Edit) -> Changed:
    server, choice = edit.server, body.preset.chosen()
    preset = server.presets.identities.get(choice.id, choice.mode)
    present = (await server.read()).individuals.get(preset.kind)
    if not present or PresetChoice.of(present.preset) != body.preset:
        await server.models.need(preset.models)
    return await edit.change(lambda s: save_following(s, choice, preset, body.cameras))


@router.delete("/recognition/{kind}")
async def stop(kind: str, edit: Edit) -> Changed:
    """Stops following them. Who they are stays."""
    return await edit.change(lambda s: stop_following(s, kind))


class ReadingChange(BaseModel):
    cameras: list[str]


@router.put("/recognition/{kind}/reading")
async def read_numbers(kind: str, body: ReadingChange, edit: Edit) -> Changed:
    """On which cameras the number that they wear is read."""
    individuals = (await edit.server.read()).individuals.get(kind)
    if not individuals:
        raise gone("kind_gone")
    if body.cameras:
        await edit.server.models.need(identity_models(individuals))
    return await edit.change(lambda s: read_on(s, kind, body.cameras))


# ---- Agrigate ---------------------------------------------------------------------------


class Exit(BaseModel):
    """Where a place lets individuals out in a camera's picture."""

    at: Point | None
    """None while the detector is looking for it."""
    marked: bool
    """By a person; else the detector finds it."""
    let_out: int
    """How many it saw come out to find it by, until it is found."""
    named: Tally | None
    """How often one who came out got the name lately."""


class AgrigatePlace(BaseModel):
    name: str
    kind: str | None
    """What people call such a place: a milking robot."""
    through: str | None
    connected: bool | None
    """None when Agrigate tells of no such place, though a camera is marked for it."""
    last: Visitor | None
    cameras: dict[str, Exit]


class AgrigateState(BaseModel):
    trouble: Trouble | None
    upstreams: list[Upstream]
    places: list[AgrigatePlace]


def exits(settings: Settings, folder: KindFolder) -> dict[str, dict[str, Exit]]:
    """Per place, on each camera that sees individuals come out of it."""
    findings, tallies = folder.exits().exits, folder.tallies()
    places: dict[str, dict[str, Exit]] = {}
    for id, camera in settings.cameras.items():
        for name, mark in camera.exits.get("agrigate", {}).items():
            finding = findings.get(id, {}).get(name)
            found = finding.exit if finding else None
            places.setdefault(name, {})[id] = Exit(
                at=found if mark == "auto" else mark,
                marked=mark != "auto",
                let_out=len(finding.let_outs) if finding else 0,
                named=tallies.get(id, {}).get(name),
            )
    return places


def _places(
    known: Sequence[Place], marked: dict[str, dict[str, Exit]], teller: Teller | None
) -> list[AgrigatePlace]:
    there = [
        AgrigatePlace(
            name=place.name,
            kind=teller.place(place.kind) if teller else None,
            through=place.through,
            connected=place.connected,
            last=place.last,
            cameras=marked.get(place.name, {}),
        )
        for place in known
    ]
    names = {place.name for place in known}
    return there + [
        AgrigatePlace(
            name=name,
            kind=None,
            through=None,
            connected=None,
            last=None,
            cameras=cameras,
        )
        for name, cameras in marked.items()
        if name not in names
    ]


@router.get("/agrigate")
async def agrigate(server: Server, edit: Edit) -> AgrigateState:
    settings = server.settings
    known: list[Place] = []
    upstreams: list[Upstream] = []
    trouble: Trouble | None = None
    if connection := settings.providers.agrigate:
        try:
            system = Agrigate(server.client, connection)
            known = await system.places()
            upstreams = await system.upstreams()
        except Unanswered as unanswered:
            trouble = unanswered.trouble
    marked = exits(settings, server.individuals.of(Agrigate.kind))
    teller = server.teller(Agrigate.kind, edit.language)
    return AgrigateState(
        trouble=trouble,
        upstreams=upstreams,
        places=_places(known, marked, teller),
    )


@router.post("/agrigate/search")
async def search(server: Server) -> list[Found]:
    return await find_agrigate(server.client)


@router.put("/agrigate")
async def connect(body: AgrigateConfig, edit: Edit) -> Changed:
    providers = ProvidersConfig(agrigate=body)
    return await edit.change(lambda s: s.having(providers=providers))


@router.delete("/agrigate")
async def disconnect(edit: Edit) -> Changed:
    return await edit.change(lambda s: s.having(providers=ProvidersConfig()))


class PlaceChange(BaseModel):
    place: str
    camera: str
    exit: Point | Literal["auto"] | None
    """None when this camera does not see it."""


@router.put("/agrigate/places")
async def mark(body: PlaceChange, edit: Edit) -> Changed:
    server = edit.server
    changed = await edit.change(
        lambda s: mark_place(s, body.camera, body.place, body.exit)
    )
    if body.exit == "auto":
        server.individuals.of(Agrigate.kind).find_again(body.camera, body.place)
        server.supervisor.restart("an exit is looked for again")
    return changed
