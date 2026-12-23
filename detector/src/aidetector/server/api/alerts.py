"""Who is told of a detection: Telegram chats and the phone alarm."""

from typing import Annotated, Any, Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from aidetector.server.alarm import new_topic, publish, subscribe_link
from aidetector.server.api.common import The
from aidetector.server.settings import edits
from aidetector.server.telegram import Pairing, PairingState
from aidetector.server.texts import text

router = APIRouter(tags=["alerts"])

Text = Annotated[str, Field(min_length=1, pattern=r"\S")]


class PairingRequest(BaseModel):
    token: Text
    destination: Literal["private", "group", "channel"] = "private"


@router.post("/telegram/pairings")
async def begin(body: PairingRequest, server: The) -> Pairing:
    """A link that connects a chat once it is opened in Telegram."""
    return await server.telegram.begin(body.token.strip(), body.destination)


@router.post("/telegram/pairings/{id}/poll")
async def poll(id: str, server: The) -> PairingState:
    return await server.telegram.poll(id)


@router.delete("/telegram/pairings/{id}", status_code=204)
def cancel(id: str, server: The) -> None:
    server.telegram.cancel(id)


class TestMessage(BaseModel):
    token: Text
    chat: Text


@router.post("/telegram/test", status_code=204)
async def test(body: TestMessage, server: The) -> None:
    await server.telegram.test(body.token.strip(), body.chat.strip())


class Recipient(BaseModel):
    id: str
    name: str
    token: str
    chat: str
    quiet: dict[str, str] | None = None
    detectors: list[str]
    """The detectors that alert it, by ID."""


@router.get("/recipients")
async def recipients(server: The) -> list[Recipient]:
    settings = await server.read()
    return [
        Recipient(
            id=id,
            **recipient,
            detectors=[
                d
                for d, detector in settings["detectors"].items()
                if edits.alerts_to(detector, id)
            ],
        )
        for id, recipient in settings["recipients"].items()
    ]


class RecipientChange(BaseModel):
    recipient: dict[str, Any]
    detectors: list[str] | None = None
    """The detectors that alert it from now on; left out, those that do now."""
    received: bool
    """Whether a person saw the test alert arrive."""


class Saved(BaseModel):
    id: str


async def _save_recipient(server, id: str | None, body: RecipientChange) -> Saved:
    presets = server.presets.valid_detectors()
    saved = await server.update(
        lambda s: edits.save_recipient(
            s, id, body.recipient, body.detectors, body.received, presets
        )
    )
    return Saved(id=saved)


@router.post("/recipients")
async def add_recipient(body: RecipientChange, server: The) -> Saved:
    return await _save_recipient(server, None, body)


@router.put("/recipients/{id}")
async def change_recipient(id: str, body: RecipientChange, server: The) -> Saved:
    return await _save_recipient(server, id, body)


@router.delete("/recipients/{id}", status_code=204)
async def delete_recipient(id: str, server: The) -> None:
    await server.update(lambda s: edits.delete_recipient(s, id))


class Alarm(BaseModel):
    topic: str
    saved: bool
    """False for a new topic to set the alarm up with."""
    outages: bool
    link: str
    """Opens the ntfy app on the topic."""
    detectors: list[str]


@router.get("/alarm")
async def alarm(server: The) -> Alarm:
    settings = await server.read()
    saved = settings.get("alarm")
    topic = saved["topic"] if saved else new_topic()
    return Alarm(
        topic=topic,
        saved=bool(saved),
        outages=bool(saved and saved.get("outages")),
        link=subscribe_link(topic),
        detectors=[
            d
            for d, detector in settings["detectors"].items()
            if detector["exporters"]["alarm"]
        ],
    )


class AlarmChange(BaseModel):
    topic: Annotated[str, Field(pattern=r"^[-_A-Za-z0-9]{1,64}$")]
    detectors: list[str]


@router.put("/alarm", status_code=204)
async def save_alarm(body: AlarmChange, server: The) -> None:
    await server.update(lambda s: edits.save_alarm(s, body.topic, body.detectors))


@router.delete("/alarm", status_code=204)
async def delete_alarm(server: The) -> None:
    await server.update(edits.delete_alarm)


class Outages(BaseModel):
    enabled: bool


@router.put("/alarm/outages", status_code=204)
async def save_outages(body: Outages, server: The) -> None:
    await server.update(lambda s: edits.save_alarm_outages(s, body.enabled))


class AlarmTest(BaseModel):
    topic: Annotated[str, Field(pattern=r"^[-_A-Za-z0-9]{1,64}$")]


@router.post("/alarm/test", status_code=204)
async def test_alarm(body: AlarmTest, server: The) -> None:
    """Rings the phone as a detection does, so a person hears whether it wakes them."""
    language = server.known().get("language")
    await publish(server.client, body.topic, text(language, "alarm.test"), "urgent")
