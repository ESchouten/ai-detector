"""What goes wrong for a person, as a code the app puts into words."""

from __future__ import annotations

from typing import Literal


class Problem(Exception):
    """Something a person can act on: a code, and what the words need.

    Whoever finds what is wrong raises it, and nobody catches it on the way:
    the API answers it as it is. Everything else is a fault, which is logged.
    """

    def __init__(
        self,
        code: str,
        status: Literal[400, 404, 409, 503] = 400,
        **params: str | int | float | None,
    ):
        super().__init__(code)
        self.code = code
        self.status = status
        self.params = {key: value for key, value in params.items() if value is not None}

    def __repr__(self) -> str:
        return f"Problem({self.code!r}, {self.params!r})"


def gone(what: str) -> Problem:
    """What a person changes no longer exists, perhaps changed on another device."""
    return Problem(f"{what}_gone", status=404)
