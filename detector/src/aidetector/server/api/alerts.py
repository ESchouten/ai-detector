"""Who is told of a detection: phones that have the app, chats on Telegram, and
phones that ring."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter
from pydantic import BaseModel, Field

from aidetector.configuration.services import AlarmConfig, RecipientConfig
from aidetector.server.api.common import Device, Server
from aidetector.server.api.snapshot import Alarm, Changed, Edit
from aidetector.server.notes import Subscription
from aidetector.server.ntfy import new_topic, publish, subscribe_link
from aidetector.server.problems import Problem
from aidetector.server.settings.alerts import (
    begin_app,
    remove_alarm,
    remove_recipient,
    save_alarm,
    save_app,
    save_recipient,
)
from aidetector.server.telegram.inbox import PairingLink
from aidetector.server.telegram.pairing import Destination, PairingState
from aidetector.server.texts import text

router = APIRouter()

Token = Annotated[str, Field(min_length=1, pattern=r"^\S+$")]


# ---- phones that have the app -----------------------------------------------------------


class PhoneAlerts(BaseModel):
    """Whether this phone takes alerts, and what it asks for them with."""

    key: str
    """The public key of this server, for the push service of the phone."""
    on: bool


@router.get("/phone")
def phone(server: Server, device: Device) -> PhoneAlerts:
    on = any(phone.id == device for phone in server.access.phones())
    return PhoneAlerts(key=server.phones.push.key, on=on)


@router.put("/phone")
async def alert_phone(
    body: Subscription, server: Server, device: Device, edit: Edit
) -> Changed:
    """Alerts this phone from now on. The first time it is greeted, which shows
    that alerts arrive."""
    known = next((d for d in server.access.devices() if d.id == device), None)
    if not known:
        raise Problem("pair_first", status=409)
    if not known.push:
        await server.phones.greet(body, text(edit.language, "phone.greeting"))
    server.access.subscribe(known.id, body, edit.language)
    return await edit.change(begin_app)


@router.delete("/phone")
def leave_phone(server: Server, device: Device, edit: Edit) -> Changed:
    server.access.subscribe(device or "", None)
    return edit.now()


class PhoneDetectors(BaseModel):
    detectors: list[str]
    """Those that alert the phones that have the app."""


@router.put("/phone/detectors")
async def change_phone_detectors(body: PhoneDetectors, edit: Edit) -> Changed:
    return await edit.change(lambda s: save_app(s, body.detectors))


# ---- Telegram ---------------------------------------------------------------------------


class NewPairing(BaseModel):
    token: Token
    destination: Destination = "private"


@router.post("/telegram/pairings")
async def begin(body: NewPairing, server: Server) -> PairingLink:
    return await server.telegram.begin(body.token, body.destination)


@router.post("/telegram/pairings/{id}/poll")
async def poll(id: str, server: Server) -> PairingState:
    """Waits some seconds for the next step."""
    return await server.telegram.poll(id)


@router.delete("/telegram/pairings/{id}", status_code=204)
def cancel(id: str, server: Server) -> None:
    server.telegram.cancel(id)


class TestMessage(BaseModel):
    token: Token
    chat: Token


@router.post("/telegram/test", status_code=204)
async def test_message(body: TestMessage, server: Server) -> None:
    await server.telegram.test(body.token, body.chat)


class RecipientChange(BaseModel):
    recipient: RecipientConfig
    detectors: list[str] | None = None
    """Those that alert it from now on; None leaves that as it is."""
    received: bool = False
    """A person saw the test message arrive, which a new chat needs."""


async def _save(edit: Edit, id: str | None, body: RecipientChange) -> Changed:
    presets = edit.server.presets.detectors.valid()
    return await edit.save(
        lambda s: save_recipient(
            s, id, body.recipient, body.detectors, body.received, presets
        )
    )


@router.post("/recipients")
async def add(body: RecipientChange, edit: Edit) -> Changed:
    return await _save(edit, None, body)


@router.put("/recipients/{id}")
async def change(id: str, body: RecipientChange, edit: Edit) -> Changed:
    return await _save(edit, id, body)


@router.delete("/recipients/{id}")
async def remove(id: str, edit: Edit) -> Changed:
    return await edit.change(lambda s: remove_recipient(s, id))


# ---- the alarm on phones ----------------------------------------------------------------


@router.post("/alarm/topic")
def topic() -> Alarm:
    """A new one to set the alarm up with, which is not saved yet."""
    topic = new_topic()
    return Alarm(topic=topic, link=subscribe_link(topic), outages=False)


@router.post("/alarm/test", status_code=204)
async def test_alarm(body: AlarmConfig, server: Server) -> None:
    """Rings as a detection does, for a person to hear whether it wakes them."""
    said = text(server.settings.language, "alarm.test")
    await publish(server.client, body.topic, said, "alarm")


class AlarmChange(BaseModel):
    alarm: AlarmConfig
    detectors: list[str]
    """Those that ring it."""


@router.put("/alarm")
async def change_alarm(body: AlarmChange, edit: Edit) -> Changed:
    topic, outages = body.alarm.topic, body.alarm.outages
    return await edit.change(lambda s: save_alarm(s, topic, outages, body.detectors))


@router.delete("/alarm")
async def turn_off_alarm(edit: Edit) -> Changed:
    return await edit.change(remove_alarm)
