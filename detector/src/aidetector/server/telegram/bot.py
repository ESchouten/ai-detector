"""A bot, as far as Telegram's Bot API is used."""

from __future__ import annotations

from typing import Any

import httpx
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from aidetector.server.problems import Problem

API = "https://api.telegram.org"
WAITS = 3
"""Seconds that Telegram waits for something to come in before it answers."""

type Json = dict[str, Any]


class User(BaseModel):
    id: int
    is_bot: bool


class Chat(BaseModel):
    id: int
    type: str
    title: str | None = None
    username: str | None = None
    first_name: str | None = None
    last_name: str | None = None

    @property
    def name(self) -> str:
        person = " ".join(filter(None, [self.first_name, self.last_name]))
        return self.title or person or self.username or str(self.id)


class SharedChat(BaseModel):
    """The group or channel a person picked."""

    request_id: int
    chat_id: int
    title: str | None = None


class Button(BaseModel):
    callback_data: str | None = None
    style: str | None = None


class Buttons(BaseModel):
    inline_keyboard: list[list[Button]] = []


class Message(BaseModel):
    message_id: int
    chat: Chat
    sender: User | None = Field(default=None, alias="from")
    text: str | None = None
    chat_shared: SharedChat | None = None
    reply_markup: Buttons = Buttons()


class Press(BaseModel):
    """A button that someone pressed under a message."""

    id: str
    sender: User = Field(alias="from")
    data: str = ""
    message: Message | None = None


class Update(BaseModel):
    """Something that came in."""

    update_id: int
    message: Message | None = None
    callback_query: Press | None = None


class Profile(BaseModel):
    first_name: str
    username: str = Field(pattern=r"^[A-Za-z0-9_]+$")


class _Sent(BaseModel):
    message_id: int


class _Webhook(BaseModel):
    url: str


class Bot:
    def __init__(self, client: httpx.AsyncClient, token: str):
        self.client = client
        self.token = token

    async def _ask(self, method: str, within: float = 10, **fields: Any) -> Any:
        """Telegram's answer; what went wrong as what a person can do about it.
        The address holds the token, so an error does not go on as its cause."""
        given = {name: value for name, value in fields.items() if value is not None}
        try:
            response = await self.client.post(
                f"{API}/bot{self.token}/{method}", json=given, timeout=within
            )
            reply = response.json()
        except httpx.HTTPError:
            raise Problem("telegram_unreachable", status=503) from None
        except ValueError:
            raise Problem("telegram_unexpected", status=503) from None
        match reply:
            case {"ok": True, "result": result}:
                return result
            case {"error_code": 401}:
                raise Problem("telegram_token_invalid")
            case {"error_code": 404} if method == "getMe":
                raise Problem("telegram_token_invalid")
            case {"error_code": 409}:
                raise Problem("telegram_in_use", status=409)
            case {"description": str(description)}:
                raise Problem("telegram_refused", description=description)
        raise Problem("telegram_unexpected", status=503)

    async def _read[T](self, kind: type[T], method: str, **fields: Any) -> T:
        answer = await self._ask(method, **fields)
        try:
            return TypeAdapter(kind).validate_python(answer)
        except ValidationError:
            raise Problem("telegram_unexpected", status=503) from None

    async def profile(self) -> Profile:
        return await self._read(Profile, "getMe")

    async def has_webhook(self) -> bool:
        """Whether another program receives what comes in."""
        return bool((await self._read(_Webhook, "getWebhookInfo")).url)

    async def updates(self, after: int | None) -> list[tuple[int, Update | None]]:
        """What came in after an update, each with its number, and None for
        what is not understood."""
        received = await self._read(
            list[Json],
            "getUpdates",
            within=WAITS + 12,
            offset=None if after is None else after + 1,
            timeout=WAITS,
            allowed_updates=["message", "callback_query"],
        )
        found: list[tuple[int, Update | None]] = []
        for each in received:
            try:
                update = Update.model_validate(each)
                found.append((update.update_id, update))
            except ValidationError:
                number = each.get("update_id")
                if isinstance(number, int):
                    found.append((number, None))
        return found

    async def send(self, chat: str, text: str, reply_markup: Json | None = None) -> int:
        """The number of the message in its chat."""
        sent = await self._read(
            _Sent, "sendMessage", chat_id=chat, text=text, reply_markup=reply_markup
        )
        return sent.message_id

    async def answer(self, press: Press, text: str) -> None:
        await self._ask("answerCallbackQuery", callback_query_id=press.id, text=text)

    async def change_buttons(self, message: Message, reply_markup: Json) -> None:
        await self._ask(
            "editMessageReplyMarkup",
            chat_id=message.chat.id,
            message_id=message.message_id,
            reply_markup=reply_markup,
        )
