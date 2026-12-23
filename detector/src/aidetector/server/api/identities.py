"""Individuals: the kinds followed, naming, who is where, the floors cameras
share, and the outside systems that know them."""

import asyncio
from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from aidetector.contract.individuals import CameraView, GraySeen, Tally
from aidetector.server.about import VERSION
from aidetector.server.api.common import The
from aidetector.server.downloads import identity_files, today, zipped
from aidetector.server.individuals import Overview, SightingDetail, Suspect
from aidetector.server.kinds import KINDS
from aidetector.server.problems import Problem, gone
from aidetector.server.providers import (
    Agrigate,
    FoundSystem,
    Place,
    Unanswered,
    connected,
    find_agrigate,
)
from aidetector.server.settings import edits
from aidetector.server.settings.form import followed_cameras
from aidetector.server.settings.presets import (
    as_followed,
    choices,
    detector_models,
    downloadable,
    file_of,
    identity_detector,
    identity_models,
    turn_off_identity,
)
from aidetector.server.storage import folder_size

router = APIRouter(tags=["identities"])

STALE = 120
"""After this many seconds without an update, what the detector wrote last does not say who is there."""
Name = Annotated[str, Field(min_length=1, max_length=80, pattern=r"\S")]
Sightings = Annotated[
    list[Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]],
    Field(min_length=1, max_length=1000),
]
Point = tuple[Annotated[float, Field(ge=0, le=1)], Annotated[float, Field(ge=0, le=1)]]


class Kind(BaseModel):
    id: str
    followed: bool
    recognised: bool
    """Whether a model recognises them, beyond following."""
    places: bool
    """Whether an outside system tells where they are."""


@router.get("/identities/kinds")
async def kinds(server: The) -> list[Kind]:
    """The kinds followed, and those of which something is still kept."""
    settings = await server.read()
    found = dict.fromkeys(
        [*settings["individuals"], *(f.kind for f in server.individuals.all())]
    )
    return [
        Kind(
            id=kind,
            followed=kind in settings["individuals"],
            recognised=bool((settings["individuals"].get(kind) or {}).get("model")),
            places=bool((settings["individuals"].get(kind) or {}).get("places"))
            and kind == Agrigate.kind,
        )
        for kind in found
    ]


class Following(BaseModel):
    mode: str | None
    auto_update: bool
    watched: dict[str, Any]


class IdentityChoice(BaseModel):
    id: str
    modes: list[str]
    kind: str
    cameras: bool
    """Whether it brings the detector that follows them, which watches cameras."""
    followed: Following | None
    """How it is followed, if it is."""


@router.get("/presets/identities")
async def identity_presets(server: The) -> list[IdentityChoice]:
    settings = await server.read()
    presets = server.presets.identities()
    files = {p.id: p for p in presets}
    found = []
    for choice in choices(files):
        preset = files[choice.id]
        saved = (settings["individuals"].get(preset.kind) or {}).get("preset")
        following = identity_detector(settings, preset.kind)
        followed = None
        if (
            saved
            and saved.get("id") == choice.id
            and file_of(choice.id, saved.get("mode")) in files
        ):
            followed = Following(
                mode=saved.get("mode"),
                auto_update=saved.get("auto_update", True) is not False,
                watched=settings["detectors"][following]["cameras"]
                if following
                else {},
            )
        found.append(
            IdentityChoice(
                id=choice.id,
                modes=list(choice.modes),
                kind=preset.kind,
                cameras=preset.detector is not None,
                followed=followed,
            )
        )
    return found


class Watched(BaseModel):
    area: list[Point] | None = None


class IdentityChange(BaseModel):
    id: str
    mode: str | None = None
    auto_update: bool = True
    watched: dict[str, Watched] | None = None
    """The cameras its detector watches; left out, those it does now."""


@router.put("/identities", status_code=204)
async def follow(body: IdentityChange, server: The) -> None:
    preset = server.presets.identity(body.id, body.mode)
    models = [*identity_models(preset.individuals), *detector_models(preset.detector)]
    if not await downloadable(server.client, server.paths.data, models):
        raise Problem("model_unavailable", status=503, preset=body.id)
    watched = (
        {id: w.model_dump(exclude_none=True) for id, w in body.watched.items()}
        if body.watched is not None
        else None
    )

    def change(settings: dict) -> None:
        chosen = preset if body.auto_update else as_followed(settings, preset)
        edits.save_identity(
            settings, chosen, body.id, body.mode, watched, body.auto_update
        )

    await server.update(change)


@router.delete("/identities/{kind}", status_code=204)
async def stop_following(kind: str, server: The) -> None:
    await server.update(lambda s: turn_off_identity(s, kind))


@router.get("/identities/{kind}/overview")
async def overview(kind: str, server: The) -> Overview:
    return await asyncio.to_thread(server.individuals.of(kind).overview)


@router.get("/identities/{kind}/names")
def names(kind: str, server: The) -> list[str]:
    """The names given so far, to choose from while typing one."""
    return server.individuals.of(kind).names()


class OnCamera(BaseModel):
    id: str
    name: str
    names: list[str]
    unnamed: int


class Last(BaseModel):
    camera: str
    seen: str


class Seen(BaseModel):
    threshold: float | None
    gray: GraySeen | None
    cameras: list[OnCamera]
    last: dict[str, Last]
    """Where each was last seen, by the camera's name."""
    suspects: list[Suspect]


@router.get("/identities/{kind}/seen")
async def seen(kind: str, server: The) -> Seen:
    """Who is on each camera now, where each was last seen, and which names to look at."""
    folder = server.individuals.of(kind)
    settings = await server.read()
    file = folder.seen()
    followed = followed_cameras(settings, kind)
    now = datetime.now().astimezone()
    cameras = []
    for id, camera in settings["cameras"].items():
        if id not in followed:
            continue
        on = file.cameras.get(id)
        fresh = (
            on and (now - datetime.fromisoformat(on.updated)).total_seconds() <= STALE
        )
        cameras.append(
            OnCamera(
                id=id,
                name=camera["name"],
                names=on.names if fresh else [],
                unnamed=on.unnamed if fresh else 0,
            )  # type: ignore[union-attr]
        )
    return Seen(
        threshold=file.threshold,
        gray=file.gray,
        cameras=cameras,
        last={
            name: Last(
                camera=settings["cameras"]
                .get(last.camera, {})
                .get("name", last.camera),
                seen=last.seen,
            )
            for name, last in file.last.items()
        },
        suspects=await asyncio.to_thread(folder.suspects),
    )


class Naming(BaseModel):
    sightings: Sightings
    name: Name
    confirmed: bool = False
    """A Yes to the detector's own guess, not a typed or picked name."""


class Named(BaseModel):
    name: str
    """In the spelling other sightings have it in."""


@router.post("/identities/{kind}/name")
def name(kind: str, body: Naming, server: The) -> Named:
    return Named(
        name=server.individuals.of(kind).name(body.sightings, body.name, body.confirmed)
    )


class Chosen(BaseModel):
    sightings: Sightings


@router.post("/identities/{kind}/unname", status_code=204)
def unname(kind: str, body: Chosen, server: The) -> None:
    server.individuals.of(kind).unname(body.sightings)


@router.post("/identities/{kind}/discard", status_code=204)
def discard(kind: str, body: Chosen, server: The) -> None:
    server.individuals.of(kind).discard(body.sightings)


class Removal(BaseModel):
    name: str | None
    """None removes them all."""


@router.post("/identities/{kind}/remove", status_code=204)
def remove(kind: str, body: Removal, server: The) -> None:
    server.individuals.of(kind).remove(body.name)


@router.get("/identities/{kind}/sightings/{id}")
def sighting(kind: str, id: str, server: The) -> SightingDetail:
    found = server.individuals.of(kind).sighting(id)
    if found is None:
        raise gone("sighting")
    return found


@router.get("/identities/{kind}/sightings/{id}/{picture}")
def picture(kind: str, id: str, picture: str, server: The) -> FileResponse:
    path = server.individuals.of(kind).picture(id, picture)
    if path is None or not path.is_file():
        raise gone("sighting")
    # A sighting's pictures never change.
    return FileResponse(
        path,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=86400"},
    )


@router.get("/identities/{kind}/facts/{name}")
async def facts(kind: str, name: str, server: The) -> dict[str, str | int | float]:
    """What the connected systems know of an individual, by the ID of each fact."""
    settings = await server.read()
    known: dict[str, str | int | float] = {}
    for system in connected(server.client, settings).values():
        if system.kind != kind:
            continue
        try:
            known.update(await system.facts(name))
        except Unanswered:
            # It does not know this one, or does not answer, which its places show.
            pass
    return known


@router.get("/kinds/{kind}/facts")
def fact_list(kind: str) -> list[dict[str, Any]]:
    """What can be known of a kind, by ID, type and choices; the app names them."""
    known = KINDS.get(kind)
    return [
        {"id": f.id, "type": f.type, "unit": f.unit, "choices": list(f.choices)}
        for f in (known.facts if known else ())
    ]


# ---- floors ---------------------------------------------------------------------------------


class PlaceOnCamera(BaseModel):
    exit: Point | None
    """Where an individual comes out of it; None while the detector looks for that."""
    marked: bool
    counted: int
    tally: Tally | None


class ProviderPlace(BaseModel):
    name: str
    kind: str | None
    """None for one the system no longer knows, which can still be marked."""
    program: str | None
    connected: bool
    last: dict[str, Any] | None
    cameras: dict[str, PlaceOnCamera]


class MapExit(BaseModel):
    name: str
    at: Point


class MapCamera(BaseModel):
    id: str
    name: str
    view: CameraView
    exits: list[MapExit]


class FloorMap(BaseModel):
    kind: str
    picture: str
    drawn: float
    width: float
    height: float
    size: float
    level: float
    places: int
    cameras: list[MapCamera]


def _places(settings: dict, known: list[Place], folder) -> list[ProviderPlace]:
    """The places a system knows and those set on a camera, with how each goes there."""
    found, tallies = folder.exits().exits, folder.tallies()
    places = {p.name: ProviderPlace(**p.model_dump(), cameras={}) for p in known}
    for id, camera in settings["cameras"].items():
        for name, mark in ((camera.get("exits") or {}).get("agrigate") or {}).items():
            place = places.setdefault(
                name,
                ProviderPlace(
                    name=name,
                    kind=None,
                    program=None,
                    connected=False,
                    last=None,
                    cameras={},
                ),
            )
            finding = found.get(id, {}).get(name)
            place.cameras[id] = PlaceOnCamera(
                exit=(finding.exit if finding else None)
                if mark == "auto"
                else tuple(mark),
                marked=mark != "auto",
                counted=len(finding.let_outs) if finding else 0,
                tally=tallies.get(id, {}).get(name),
            )
    return list(places.values())


@router.get("/identities/maps")
async def maps(server: The) -> list[FloorMap]:
    """The floors two or more cameras share, to show who is where on them."""
    settings = await server.read()
    places = _places(settings, [], server.individuals.of(Agrigate.kind))
    found = []
    for kind in settings["individuals"]:
        for floor in server.individuals.of(kind).maps():
            cameras = [
                MapCamera(
                    id=id,
                    name=camera["name"],
                    view=floor.cameras[id],
                    exits=[
                        MapExit(name=p.name, at=p.cameras[id].exit)  # type: ignore[arg-type]
                        for p in places
                        if id in p.cameras and p.cameras[id].exit
                    ],
                )
                for id, camera in settings["cameras"].items()
                if id in floor.cameras
            ]
            if len(cameras) > 1:
                found.append(
                    FloorMap(**floor.model_dump(exclude={"cameras"}), cameras=cameras)
                )
    return found


@router.get("/identities/{kind}/maps/{picture}")
def map_picture(kind: str, picture: str, server: The) -> FileResponse:
    path = server.individuals.of(kind).map_picture(picture)
    if path is None or not path.is_file():
        raise gone("map")
    return FileResponse(
        path, media_type="image/webp", headers={"Cache-Control": "no-cache"}
    )


# ---- what is kept ---------------------------------------------------------------------------


class Storage(BaseModel):
    bytes: int
    named: int
    other: int


@router.get("/identities/storage")
async def storage(server: The) -> Storage | None:
    """Disk space and sighting counts of the individuals folder, or None before it exists."""
    size = await asyncio.to_thread(folder_size, server.paths.individuals)
    if size is None:
        return None
    counts = [folder.counts() for folder in server.individuals.all()]
    return Storage(
        bytes=size, named=sum(c[0] for c in counts), other=sum(c[1] for c in counts)
    )


@router.get("/identities/export/count")
async def export_count(server: The) -> int:
    """How many pictures an export of the named holds."""

    def count() -> int:
        return sum(
            n.file.crops for folder in server.individuals.all() for n in folder.named()
        )

    return await asyncio.to_thread(count)


@router.get("/identities/export")
def export(server: The) -> StreamingResponse:
    if not any(folder.named() for folder in server.individuals.all()):
        raise Problem("none_named", status=404)
    return StreamingResponse(
        zipped(identity_files(server.individuals, VERSION)),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="AI-Detector-identities-{today()}.zip"'
        },
    )


# ---- outside systems ------------------------------------------------------------------------


class ProviderState(BaseModel):
    url: str
    token: str
    problem: Literal["unreachable", "token"] | None
    places: list[ProviderPlace]


@router.get("/providers/agrigate")
async def provider(server: The) -> ProviderState | None:
    settings = await server.read()
    saved = (settings.get("providers") or {}).get("agrigate")
    if not saved:
        return None
    system = Agrigate(server.client, saved)
    try:
        known, problem = await system.places(), None
    except Unanswered as error:
        known, problem = [], error.problem
    return ProviderState(
        url=saved["url"],
        token=saved.get("token") or "",
        problem=problem,
        places=_places(settings, known, server.individuals.of(system.kind)),
    )


@router.post("/providers/agrigate/search")
async def search(server: The) -> list[FoundSystem]:
    """Agrigate on this computer and its network."""
    return await find_agrigate(server.client)


class ProviderChange(BaseModel):
    url: Annotated[str, Field(pattern=r"^https?://")]
    token: str = ""


@router.put("/providers/agrigate", status_code=204)
async def save_provider(body: ProviderChange | None, server: The) -> None:
    def change(settings: dict) -> None:
        providers = dict(settings.get("providers") or {})
        providers["agrigate"] = (
            {"url": body.url.strip(), "token": body.token.strip() or None}
            if body
            else None
        )
        settings["providers"] = providers

    await server.update(change)


class PlaceChange(BaseModel):
    camera: str
    place: Name
    exit: Point | Literal["auto"] | None
    """A point a person marked, `auto` to find it on this camera, or None for not on this camera."""


@router.put("/providers/agrigate/places", status_code=204)
async def save_place(body: PlaceChange, server: The) -> None:
    if body.exit == "auto":
        # Finding it again drops what the detector counted for that pair.
        server.individuals.of(Agrigate.kind).forget_exit(body.camera, body.place)
    exit = list(body.exit) if isinstance(body.exit, tuple) else body.exit
    # The detector reads exits.json only as it starts.
    await server.update(
        lambda s: edits.save_place(s, body.camera, body.place, exit),
        restart=body.exit == "auto",
    )


@router.get("/identities/{kind}/readers")
async def readers(kind: str, server: The) -> list[str] | None:
    """The cameras the readers of a kind read, or None when it has no reader."""
    return edits.reader_cameras(await server.read(), kind)


class ReaderCameras(BaseModel):
    cameras: list[str]


@router.put("/identities/{kind}/readers", status_code=204)
async def save_readers(kind: str, body: ReaderCameras, server: The) -> None:
    individuals = (await server.read())["individuals"].get(kind)
    if (
        body.cameras
        and individuals
        and not await downloadable(
            server.client, server.paths.data, identity_models(individuals)
        )
    ):
        raise Problem("model_unavailable", status=503)
    await server.update(lambda s: edits.choose_reader_cameras(s, kind, body.cameras))
