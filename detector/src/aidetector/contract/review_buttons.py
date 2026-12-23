"""The 👍 and 👎 under an alert on Telegram, by which people review its
recording. The detector sends them with the alert, and the server reads which
one is pressed."""

import re

_PRESSED = re.compile(r"review:([a-f0-9]{32}):(approved|rejected)")


def review_buttons(event: str, approved: bool | None = None) -> dict[str, object]:
    """Telegram's `reply_markup`, with the button that was pressed in colour."""

    def button(thumb: str, stage: str, style: str | None) -> dict[str, str]:
        shown = {"text": thumb, "callback_data": f"review:{event}:{stage}"}
        return {**shown, "style": style} if style else shown

    up = button("👍", "approved", "success" if approved is True else None)
    down = button("👎", "rejected", "danger" if approved is False else None)
    return {"inline_keyboard": [[up, down]]}


def reviewed(pressed: str) -> tuple[str, bool] | None:
    """The event and whether it was approved, unless it is another button."""
    found = _PRESSED.fullmatch(pressed)
    return (found[1], found[2] == "approved") if found else None
