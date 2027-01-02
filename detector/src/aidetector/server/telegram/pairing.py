"""Connecting a chat. A person opens a link to the bot, picks the group or
channel if that is what has to get the alerts, and confirms the test message
that arrives there. From then on it is certain that alerts arrive."""

from __future__ import annotations

import secrets
from typing import Literal

from pydantic import BaseModel

from aidetector.server.telegram.bot import Bot, Json, Message, Press, Update
from aidetector.server.texts import text

Destination = Literal["private", "group", "channel"]

# What a person must allow in a channel is only posting.
_RIGHTS = {
    "is_anonymous": False,
    "can_manage_chat": True,
    "can_delete_messages": False,
    "can_manage_video_chats": False,
    "can_restrict_members": False,
    "can_promote_members": False,
    "can_change_info": False,
    "can_invite_users": False,
    "can_post_stories": False,
    "can_edit_stories": False,
    "can_delete_stories": False,
    "can_post_messages": True,
}


class PairedChat(BaseModel):
    id: str
    name: str


class PairingState(BaseModel):
    step: Literal["open", "choose", "confirm", "connected"]
    """What a person has to do now in Telegram."""
    chat: PairedChat | None = None


class Pairing:
    def __init__(
        self, bot: Bot, destination: Destination, language: str, expires: float
    ):
        self.bot = bot
        self.destination = destination
        self.language = language
        self.expires = expires
        self.id = secrets.token_urlsafe(32)
        self.code = secrets.token_urlsafe(24)
        """In the link, apart from the ID: who sees the link learns nothing."""
        self.state = PairingState(step="open")
        self._request = secrets.randbelow(2**31 - 1) + 1
        self._person: int | None = None
        """Who opened the link, and has to do the rest too."""
        self._confirmation: int | None = None
        """The test message in the chat."""

    async def received(self, update: Update) -> None:
        match self.state.step, update.message, update.callback_query:
            case "open", Message() as message, _ if self._opens(message):
                self._person = message.chat.id
                if self.destination == "private":
                    chat = PairedChat(id=str(message.chat.id), name=message.chat.name)
                    await self._ask_to_confirm(chat)
                else:
                    await self._ask_to_choose(self.destination)
            case "choose", Message(chat_shared=chosen) as message, _ if (
                chosen
                and message.chat.id == self._person
                and chosen.request_id == self._request
            ):
                name = chosen.title or text(
                    self.language, f"telegram.my_{self.destination}"
                )
                chat = PairedChat(id=str(chosen.chat_id), name=name)
                await self._ask_to_confirm(chat)
            case "confirm", _, Press() as press if self._confirms(press):
                await self.bot.answer(press, text(self.language, "telegram.connected"))
                self.state = PairingState(step="connected", chat=self.state.chat)

    def _opens(self, message: Message) -> bool:
        return (
            message.text == f"/start {self.code}"
            and message.chat.type == "private"
            and message.sender is not None
            and not message.sender.is_bot
        )

    def _confirms(self, press: Press) -> bool:
        chat = self.state.chat
        return (
            chat is not None
            and press.data == self.code
            and press.sender.id == self._person
            and press.message is not None
            and press.message.message_id == self._confirmation
            and str(press.message.chat.id) == chat.id
        )

    async def _ask_to_choose(self, destination: Literal["group", "channel"]) -> None:
        """With a button on which Telegram shows the person's own chats."""
        channel = destination == "channel"
        needs: Json = {"bot_is_member": True}
        if channel:
            needs = {
                "user_administrator_rights": _RIGHTS,
                "bot_administrator_rights": _RIGHTS,
            }
        button = {
            "text": text(self.language, f"telegram.choose_{destination}_button"),
            "request_chat": {
                "request_id": self._request,
                "chat_is_channel": channel,
                "request_title": True,
                **needs,
            },
        }
        keyboard = {
            "keyboard": [[button]],
            "resize_keyboard": True,
            "one_time_keyboard": True,
        }
        question = text(self.language, f"telegram.choose_{destination}")
        await self.bot.send(str(self._person), question, keyboard)
        self.state = PairingState(step="choose")

    async def _ask_to_confirm(self, chat: PairedChat) -> None:
        button = {
            "text": text(self.language, "telegram.confirm_button"),
            "callback_data": self.code,
        }
        question = text(self.language, "telegram.confirm")
        buttons = {"inline_keyboard": [[button]]}
        self._confirmation = await self.bot.send(chat.id, question, buttons)
        self.state = PairingState(step="confirm", chat=chat)
