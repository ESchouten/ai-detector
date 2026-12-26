"""Tasks for a real helper process."""

import os
from pathlib import Path
from threading import Event


def tell(what: str) -> dict[str, str]:
    print("printed é")
    os.write(1, b"written by native code\n")
    return {"told": what}


def fail() -> None:
    raise ValueError("it does not work")


def crash() -> None:
    os._exit(47)


def hang(file: str) -> None:
    print("hanging")
    Path(file).write_text(str(os.getpid()))
    Event().wait()
