"""Telegram: connecting a chat, a test message, and the 👍 and 👎 under alerts.

The detector sends the alerts. The server reads what comes back to each bot,
also while monitoring is paused: a pressed thumb becomes the recording's
review, and while a chat is being connected those same messages tell which
chat it is. Telegram gives each bot's messages to one reader at a time, so
connecting and reviews read through one inbox per bot.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import secrets
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx
from pydantic import BaseModel

from aidetector.server.problems import Problem
from aidetector.server.recordings import Archive
from aidetector.server.texts import text

logger = logging.getLogger(__name__)

PAIRING_FOR = 5 * 60
RETRY_AFTER = 30.0
type Destination = Literal["private", "group", "channel"]
type Language = Callable[[], str | None]


class Bot(BaseModel):
    name: str
    username: str


class Chat(BaseModel):
    id: str
    name: str


class Pairing(BaseModel):
    """A link that connects a chat, until it expires."""

    id: str
    bot: Bot
    url: str
    expires: float


class PairingState(BaseModel):
    state: Literal["waiting", "choosing", "confirming", "matched"]
    chat: Chat | None = None


class TelegramApi:
    """The Bot API, with its failures as what a person can do about them."""

    def __init__(
        self, client: httpx.AsyncClient, base: str = "https://api.telegram.org"
    ):
        self.client = client
        self.base = base

    async def call(
        self, token: str, method: str, wait: float = 10, **fields: Any
    ) -> Any:
        try:
            response = await self.client.post(
                f"{self.base}/bot{token}/{method}",
                json={key: value for key, value in fields.items() if value is not None},
                timeout=wait,
            )
            reply = response.json()
        except httpx.HTTPError as error:
            raise Problem("telegram_unreachable", status=503) from error
        except ValueError as error:
            raise Problem("telegram_unexpected", status=503) from error
        if not isinstance(reply, dict):
            raise Problem("telegram_unexpected", status=503)
        if reply.get("ok") is True:
            return reply.get("result")
        code = reply.get("error_code")
        if code == 401 or (method == "getMe" and code == 404):
            raise Problem("telegram_token_invalid")
        if code == 409:
            raise Problem("telegram_in_use", status=409)
        raise Problem(
            "telegram_refused", description=str(reply.get("description") or "")
        )

    async def bot(self, token: str) -> Bot:
        me = await self.call(token, "getMe")
        if not (
            isinstance(me, dict)
            and me.get("is_bot") is True
            and re.fullmatch(r"[A-Za-z0-9_]+", str(me.get("username", "")))
        ):
            raise Problem("telegram_unexpected", status=503)
        return Bot(
            name=str(me.get("first_name") or me["username"]), username=me["username"]
        )

    async def updates(self, token: str, offset: int | None) -> list[dict[str, Any]]:
        updates = await self.call(
            token,
            "getUpdates",
            wait=15,
            offset=offset,
            timeout=3,
            limit=100,
            allowed_updates=["message", "callback_query"],
        )
        if not isinstance(updates, list):
            raise Problem("telegram_unexpected", status=503)
        return [update for update in updates if isinstance(update, dict)]

    async def send(
        self, token: str, chat: str | int, message: str, **fields: Any
    ) -> int:
        sent = await self.call(
            token, "sendMessage", chat_id=chat, text=message, **fields
        )
        return int(sent["message_id"]) if isinstance(sent, dict) else 0


def chat_name(chat: dict[str, Any]) -> str:
    person = " ".join(
        str(chat[key]) for key in ("first_name", "last_name") if chat.get(key)
    )
    return str(chat.get("title") or person or chat.get("username") or chat.get("id"))


class Inbox:
    """One reader per bot of what comes back: connecting has it to itself,
    reviews read in between."""

    def __init__(
        self, api: TelegramApi, received: Callable[[str, dict], Awaitable[None]]
    ):
        self.api = api
        self.received = received
        self._offsets: dict[str, int] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    def lock(self, token: str) -> asyncio.Lock:
        return self._locks.setdefault(token, asyncio.Lock())

    async def read(
        self, token: str, consume: Callable[[dict], Awaitable[None]] | None = None
    ):
        offset = self._offsets.get(token)
        for update in await self.api.updates(token, offset):
            number = update.get("update_id")
            if not isinstance(number, int) or (offset is not None and number < offset):
                continue
            await self.received(token, update)
            if consume:
                await consume(update)
            offset = number + 1
            self._offsets[token] = offset


@dataclass
class _Session:
    id: str
    token: str
    code: str
    destination: Destination
    expires: float
    request: int = field(default_factory=lambda: secrets.randbelow(2**31 - 2) + 1)
    user: int | None = None
    chat: Chat | None = None
    message: int | None = None
    confirmed: bool = False


class Telegram:
    def __init__(
        self,
        api: TelegramApi,
        archive: Archive,
        recipients: Callable[[], list[dict[str, Any]]],
        language: Language,
        clock: Callable[[], float] = time.time,
    ):
        self.api = api
        self.archive = archive
        self.recipients = recipients
        self.language = language
        self.clock = clock
        self.inbox = Inbox(api, self._received)
        self._sessions: dict[str, _Session] = {}
        self._retry: dict[str, float] = {}

    # ---- connecting a chat ---------------------------------------------------------------

    def _expire(self) -> None:
        for id, session in list(self._sessions.items()):
            if session.expires <= self.clock():
                del self._sessions[id]

    def _session(self, id: str) -> _Session:
        self._expire()
        session = self._sessions.get(id)
        if session is None:
            raise Problem("telegram_pairing_expired", status=404)
        return session

    async def begin(self, token: str, destination: Destination) -> Pairing:
        self._expire()
        if any(s.token == token and not s.confirmed for s in self._sessions.values()):
            raise Problem("telegram_busy", status=409)
        session = _Session(
            id=secrets.token_urlsafe(32),
            token=token,
            code=secrets.token_urlsafe(24),
            destination=destination,
            expires=self.clock() + PAIRING_FOR,
        )
        self._sessions[session.id] = session
        try:
            bot = await self.api.bot(token)
            webhook = await self.api.call(token, "getWebhookInfo")
            if isinstance(webhook, dict) and webhook.get("url"):
                raise Problem("telegram_webhook", status=409)
        except BaseException:
            self._sessions.pop(session.id, None)
            raise
        self._session(session.id)  # Not when it expired while Telegram was asked.
        return Pairing(
            id=session.id,
            bot=bot,
            url=f"https://t.me/{bot.username}?start={session.code}",
            expires=session.expires,
        )

    async def poll(self, id: str) -> PairingState:
        session = self._session(id)
        if not session.confirmed:
            async with self.inbox.lock(session.token):
                await self.inbox.read(
                    session.token, lambda update: self._pairing(session, update)
                )
            # A link that expired or was cancelled while Telegram answered connects nothing.
            self._session(id)
        if session.chat:
            state = "matched" if session.confirmed else "confirming"
            return PairingState(state=state, chat=session.chat)
        return PairingState(state="choosing" if session.user else "waiting")

    def cancel(self, id: str) -> None:
        self._sessions.pop(id, None)

    async def _pairing(self, session: _Session, update: dict[str, Any]) -> None:
        if session.confirmed:
            return
        language = self.language()
        callback = update.get("callback_query") or {}
        pressed = callback.get("message") or {}
        sender = callback.get("from") or {}
        if (
            session.chat
            and callback.get("data") == session.code
            and sender.get("id") == session.user
            and not sender.get("is_bot")
            and str((pressed.get("chat") or {}).get("id")) == session.chat.id
            and pressed.get("message_id") == session.message
        ):
            await self.api.call(
                session.token,
                "answerCallbackQuery",
                callback_query_id=callback["id"],
                text=text(language, "telegram.connected"),
            )
            session.confirmed = True
            return
        message = update.get("message") or {}
        chat = message.get("chat") or {}
        sender = message.get("from") or {}
        if (
            chat.get("type") != "private"
            or sender.get("is_bot")
            or sender.get("id") != chat.get("id")
        ):
            return
        if session.user is None and message.get("text") == f"/start {session.code}":
            session.user = sender["id"]
            if session.destination == "private":
                await self._confirm(
                    session, Chat(id=str(chat["id"]), name=chat_name(chat))
                )
            else:
                await self._ask_chat(session)
            return
        shared = message.get("chat_shared") or {}
        if (
            session.chat is None
            and session.user == sender.get("id")
            and shared.get("request_id") == session.request
        ):
            mine = {"group": "telegram.my_group", "channel": "telegram.my_channel"}
            await self._confirm(
                session,
                Chat(
                    id=str(shared["chat_id"]),
                    name=shared.get("title")
                    or text(language, mine[session.destination]),
                ),
            )

    async def _ask_chat(self, session: _Session) -> None:
        group = session.destination == "group"
        # Only posting is needed in a channel; a group must already have the bot.
        rights = {
            "is_anonymous": False,
            "can_manage_chat": True,
            "can_post_messages": True,
            **{
                right: False
                for right in (
                    "can_delete_messages",
                    "can_manage_video_chats",
                    "can_restrict_members",
                    "can_promote_members",
                    "can_change_info",
                    "can_invite_users",
                    "can_post_stories",
                    "can_edit_stories",
                    "can_delete_stories",
                )
            },
        }
        language = self.language()
        request = {
            "request_id": session.request,
            "chat_is_channel": not group,
            "request_title": True,
            **(
                {"bot_is_member": True}
                if group
                else {
                    "user_administrator_rights": rights,
                    "bot_administrator_rights": rights,
                }
            ),
        }
        kind = "group" if group else "channel"
        await self.api.send(
            session.token,
            session.user or 0,
            text(language, f"telegram.choose_{kind}"),
            reply_markup={
                "resize_keyboard": True,
                "one_time_keyboard": True,
                "keyboard": [
                    [
                        {
                            "text": text(language, f"telegram.choose_{kind}_button"),
                            "request_chat": request,
                        }
                    ]
                ],
            },
        )

    async def _confirm(self, session: _Session, chat: Chat) -> None:
        language = self.language()
        session.message = await self.api.send(
            session.token,
            chat.id,
            text(language, "telegram.confirm"),
            reply_markup={
                "inline_keyboard": [
                    [
                        {
                            "text": text(language, "telegram.confirm_button"),
                            "callback_data": session.code,
                        }
                    ]
                ]
            },
        )
        session.chat = chat

    async def test(self, token: str, chat: str) -> None:
        await self.api.send(token, chat, text(self.language(), "telegram.test"))

    # ---- reviews -------------------------------------------------------------------------

    async def run(self) -> None:
        """Reads every second what came back to the saved bots; a bot that
        fails is tried again after half a minute."""
        while True:
            await self.read_reviews()
            await asyncio.sleep(1)

    async def read_reviews(self) -> None:
        """Takes what came back to each saved bot, unless connecting a chat reads it now."""
        tokens = {recipient["token"] for recipient in self.recipients()}
        await asyncio.gather(*(self._review(token) for token in tokens))

    async def _review(self, token: str) -> None:
        lock = self.inbox.lock(token)
        if self._retry.get(token, 0) > self.clock() or lock.locked():
            return
        async with lock:
            try:
                await self.inbox.read(token)
                self._retry.pop(token, None)
            except (Problem, OSError, ValueError) as error:
                # Also a review the archive could not save: its update is read again.
                self._retry[token] = self.clock() + RETRY_AFTER
                logger.warning("Telegram reviews retry in 30 seconds: %s", error)

    async def _received(self, token: str, update: dict[str, Any]) -> None:
        callback = update.get("callback_query") or {}
        found = re.fullmatch(
            r"review:([a-f0-9]{32}):(approved|rejected)", str(callback.get("data", ""))
        )
        if not found:
            return
        event, approved = found[1], found[2] == "approved"
        message = callback.get("message") or {}
        chat = message.get("chat") or {}
        language = self.language()
        allowed = not (callback.get("from") or {}).get("is_bot") and any(
            recipient["token"] == token
            and (
                recipient["chat"] == str(chat.get("id"))
                or (
                    chat.get("username")
                    and recipient["chat"].lower() == "@" + chat["username"].lower()
                )
            )
            for recipient in self.recipients()
        )
        saved = False
        if not allowed:
            answer = "telegram.not_connected"
        else:
            try:
                saved = await asyncio.to_thread(
                    self.archive.review_event, event, approved, "telegram"
                )
            except (OSError, ValueError):
                await self._answer(
                    token, callback, text(language, "telegram.review_failed")
                )
                raise
            answer = (
                "telegram.gone"
                if not saved
                else "telegram.confirmed"
                if approved
                else "telegram.rejected"
            )
        await self._answer(token, callback, text(language, answer))
        if saved and message:
            await self._show(token, message, callback["data"], event, approved)

    async def _answer(self, token: str, callback: dict[str, Any], answer: str) -> None:
        # An expired button must not bring a saved review back over a later one.
        with contextlib.suppress(Problem):
            await self.api.call(
                token,
                "answerCallbackQuery",
                callback_query_id=callback["id"],
                text=answer,
            )

    async def _show(
        self, token: str, message: dict, pressed: str, event: str, approved: bool
    ):
        """Colours the pressed thumb, so the choice stays visible in the chat."""
        shown = (message.get("reply_markup") or {}).get("inline_keyboard") or []
        coloured = next((b for row in shown for b in row if b.get("style")), None)
        # Telegram refuses an edit that changes nothing.
        if coloured and coloured.get("callback_data") == pressed:
            return
        buttons = [
            {
                "text": "👍",
                "callback_data": f"review:{event}:approved",
                **({"style": "success"} if approved else {}),
            },
            {
                "text": "👎",
                "callback_data": f"review:{event}:rejected",
                **({} if approved else {"style": "danger"}),
            },
        ]
        try:
            await self.api.call(
                token,
                "editMessageReplyMarkup",
                chat_id=message["chat"]["id"],
                message_id=message["message_id"],
                reply_markup={"inline_keyboard": [buttons]},
            )
        except Problem as problem:
            logger.warning(
                "The review could not be shown on the alert: %s", problem.code
            )
