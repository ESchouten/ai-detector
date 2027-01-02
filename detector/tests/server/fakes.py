"""What stands in for the programs and services outside the server."""

from pathlib import Path

import httpx
from distlib.scripts import ScriptMaker

PROGRAMS = Path(__file__).parent / "programs"
FORMER_GOOGLE_MODELS = [
    f"gemini/gemini-{name}"
    for name in (
        "3.8-flash",
        "3.7-flash",
        "3.6-flash",
        "3.5-flash",
        "3.5-flash-lite",
        "3.1-flash-lite",
    )
]
"""What version 1.0 saved in a connection to Google."""


def program(directory: Path, name: str) -> Path:
    """One of the programs in place of the real ones, as this system runs one:
    `name`, or `name.exe` on Windows."""
    [made] = ScriptMaker(str(PROGRAMS), str(directory)).make(f"{name}.py")
    path = Path(made)
    return path if path.suffix == ".exe" else path.rename(directory / name)


class Outside:
    """The services the server asks over HTTP, each answering by its host."""

    def __init__(self):
        self.requests: list[httpx.Request] = []
        self.replies = {
            "api.github.com": lambda request: httpx.Response(200, json=[]),
            "ntfy.sh": lambda request: httpx.Response(200, json={}),
            # Where the presets' models are published.
            "github.com": lambda request: httpx.Response(206, content=b"m"),
            "huggingface.co": lambda request: httpx.Response(206, content=b"m"),
        }

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self.replies.get(request.url.host)
        assert reply, f"Unexpected request to {request.url.host}"
        return reply(request)

    def to(self, host):
        return [request for request in self.requests if request.url.host == host]

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self))
