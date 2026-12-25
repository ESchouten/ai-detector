"""The 👍 and 👎 that people press under alerts, saved with the recording."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable, Iterable

from aidetector.configuration.services import RecipientConfig
from aidetector.contract.review_buttons import review_buttons, reviewed
from aidetector.server.problems import Problem
from aidetector.server.recordings import Archive
from aidetector.server.telegram.bot import Bot, Message, Press
from aidetector.server.texts import text

logger = logging.getLogger(__name__)


class Reviews:
    def __init__(
        self,
        archive: Archive,
        recipients: Callable[[], Iterable[RecipientConfig]],
        language: Callable[[], str | None],
    ):
        self.archive = archive
        self.recipients = recipients
        self.language = language

    async def received(self, bot: Bot, press: Press) -> None:
        """Raises OSError or ValueError when it cannot be saved."""
        review = reviewed(press.data)
        if not review or not press.message:
            return
        event, approved = review
        if not self._gets_alerts(bot, press.message) or press.sender.is_bot:
            return await self._answer(bot, press, "telegram.not_connected")
        try:
            saved = await asyncio.to_thread(
                self.archive.review_event, event, approved, "telegram"
            )
        except (OSError, ValueError):
            await self._answer(bot, press, "telegram.review_failed")
            raise
        if not saved:
            return await self._answer(bot, press, "telegram.gone")
        verdict = "telegram.confirmed" if approved else "telegram.rejected"
        await self._answer(bot, press, verdict)
        await self._show(bot, press.message, press.data, event, approved)

    def _gets_alerts(self, bot: Bot, message: Message) -> bool:
        """A recipient can also be a public chat, by its name."""
        names = {str(message.chat.id)}
        if message.chat.username:
            names.add(f"@{message.chat.username.lower()}")
        return any(
            recipient.token == bot.token and recipient.chat.lower() in names
            for recipient in self.recipients()
        )

    async def _answer(self, bot: Bot, press: Press, answer: str) -> None:
        # Telegram refuses this some time after the press. The review is saved.
        with contextlib.suppress(Problem):
            await bot.answer(press, text(self.language(), answer))

    async def _show(
        self, bot: Bot, message: Message, pressed: str, event: str, approved: bool
    ) -> None:
        """Colours the button, so that the review stays visible in the chat."""
        buttons = [b for row in message.reply_markup.inline_keyboard for b in row]
        # Telegram refuses a change that changes nothing.
        if any(button.style and button.callback_data == pressed for button in buttons):
            return
        try:
            await bot.change_buttons(message, review_buttons(event, approved))
        except Problem as problem:
            logger.warning("The alert does not show its review: %s", problem.code)
