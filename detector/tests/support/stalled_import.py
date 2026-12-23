"""An import that hangs, as that of a native library can."""

from threading import Event


def stalled() -> None:
    pass


Event().wait()
