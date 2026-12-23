"""Reads what comes in for each bot. Telegram gives it to one reader at a time,
so connecting a chat and the reviews are told by the same reader."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import httpx
from pydantic import BaseModel

from aidetector.configuration.services import RecipientConfig
from aidetector.server.problems import Problem, gone
from aidetector.server.recordings import Archive
from aidetector.server.telegram.bot import Bot
from aidetector.server.telegram.pairing import Destination, Pairing, PairingState
from aidetector.server.telegram.reviews import Reviews
from aidetector.server.texts import text

logger = logging.getLogger(__name__)

PAIRING_FOR = 5 * 60.0
AGAIN = 30.0


class PairingLink(BaseModel):
    id: str
    bot: str
    """The name people see."""
    url: str
    expires: float


@dataclass
class _Inbox:
    reading: asyncio.Lock = field(default_factory=asyncio.Lock)
    last: int | None = None
    """The last update that was dealt with."""
    not_before: float = 0
    """After something went wrong, reviews wait until then."""


class Telegram:
    def __init__(
        self,
        client: httpx.AsyncClient,
        archive: Archive,
        recipients: Callable[[], Iterable[RecipientConfig]],
        language: Callable[[], str | None],
        now: Callable[[], float] = time.time,
    ):
        self.client = client
        self.recipients = recipients
        self.language = language
        self.now = now
        self.reviews = Reviews(archive, recipients, language)
        self._pairings: dict[str, Pairing] = {}
        self._inboxes: dict[str, _Inbox] = {}

    def _inbox(self, token: str) -> _Inbox:
        return self._inboxes.setdefault(token, _Inbox())

    async def _read(self, bot: Bot, inbox: _Inbox) -> None:
        for number, update in await bot.updates(inbox.last):
            if update:
                if update.callback_query:
                    await self.reviews.received(bot, update.callback_query)
                for pairing in self._connecting(bot.token):
                    await pairing.received(update)
            inbox.last = number

    # ---- connecting a chat ---------------------------------------------------------------

    def _connecting(self, token: str) -> list[Pairing]:
        open = [each for each in self._pairings.values() if each.expires > self.now()]
        self._pairings = {pairing.id: pairing for pairing in open}
        return [pairing for pairing in open if pairing.bot.token == token]

    def _pairing(self, id: str) -> Pairing:
        pairing = self._pairings.get(id)
        if not pairing or pairing.expires <= self.now():
            raise gone("telegram_pairing_gone")
        return pairing

    async def begin(self, token: str, destination: Destination) -> PairingLink:
        bot = Bot(self.client, token)
        profile = await bot.profile()
        if await bot.has_webhook():
            raise Problem("telegram_webhook", status=409)
        expires = self.now() + PAIRING_FOR
        pairing = Pairing(bot, destination, self.language() or "en", expires)
        self._pairings[pairing.id] = pairing
        return PairingLink(
            id=pairing.id,
            bot=profile.first_name,
            url=f"https://t.me/{profile.username}?start={pairing.code}",
            expires=expires,
        )

    async def poll(self, id: str) -> PairingState:
        """How far it is, after waiting for something to come in."""
        pairing = self._pairing(id)
        before, inbox = pairing.state, self._inbox(pairing.bot.token)
        async with inbox.reading:
            # Whoever read before this may have brought it further.
            if pairing.state == before and before.step != "connected":
                await self._read(pairing.bot, inbox)
        return self._pairing(id).state

    def cancel(self, id: str) -> None:
        self._pairings.pop(id, None)

    async def test(self, token: str, chat: str) -> None:
        message = text(self.language(), "telegram.test")
        await Bot(self.client, token).send(chat, message)

    # ---- reviews -------------------------------------------------------------------------

    async def run(self) -> None:
        while True:
            await self.read_reviews()
            await asyncio.sleep(1)

    async def read_reviews(self) -> None:
        tokens = {recipient.token for recipient in self.recipients()}
        bots = [Bot(self.client, token) for token in tokens]
        await asyncio.gather(*map(self._read_reviews, bots))

    async def _read_reviews(self, bot: Bot) -> None:
        inbox = self._inbox(bot.token)
        if inbox.not_before > self.now() or inbox.reading.locked():
            return
        async with inbox.reading:
            try:
                await self._read(bot, inbox)
            except (Problem, OSError, ValueError) as error:
                # A review that cannot be saved is read again too.
                inbox.not_before = self.now() + AGAIN
                logger.warning("Reviews on Telegram wait: %s", error)
