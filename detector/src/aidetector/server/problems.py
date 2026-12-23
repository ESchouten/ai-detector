"""What goes wrong for a person: a code, which the app puts into words."""

from __future__ import annotations

from typing import Literal


class Problem(Exception):
    """Something a person can do something about.

    Who finds it raises it, and nobody on the way catches it: the API answers
    with the code and what its words need. Everything else is a fault, which
    is logged.
    """

    def __init__(
        self,
        code: str,
        status: Literal[400, 401, 403, 404, 409, 503] = 400,
        **params: str | int | float | None,
    ):
        super().__init__(code)
        self.code = code
        self.status = status
        self.params = {
            name: value for name, value in params.items() if value is not None
        }

    def __repr__(self) -> str:
        return f"Problem({self.code!r}, {self.params!r})"


def gone(what: str) -> Problem:
    """What a person changes is no longer there, perhaps by another device."""
    return Problem(f"{what}_gone", status=404)
