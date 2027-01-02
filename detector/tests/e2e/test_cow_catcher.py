"""A farmer sets up Cow Catcher as the app does it, and is told of a mounting."""

import json
from datetime import datetime, timedelta

import httpx

from tests.e2e.conftest import until
from tests.e2e.telegram import FARMER, GROUP

TOKEN = "999:not-a-real-token"


def at(minutes: int) -> str:
    return (datetime.now() + timedelta(minutes=minutes)).strftime("%H:%M")


def test_from_setup_to_an_alert_and_its_review(camera, telegram, server):
    address, data = server
    # Not by a proxy, which this computer may need for other sites.
    client = httpx.Client(base_url=f"{address}/api/v1", timeout=120, trust_env=False)

    def ask(method: str, path: str, body=None):
        answer = client.request(method, path, json=body)
        assert answer.is_success, f"{method} {path}: {answer.text}"
        return answer.json() if answer.content else None

    def alert(chat: dict) -> dict | None:
        sent = [each for each in telegram.messages if each["chat"] is chat]
        return next((each for each in sent if "caption" in each), None)

    # A camera is saved once it gave a picture.
    check = ask("POST", "/cameras/checks", {"source": camera})
    barn = {"name": "Barn", "source": camera, "check": check["id"]}
    barn = ask("POST", "/cameras", barn)["id"]
    task = {"kind": "cow", "preset": "cow-catcher", "cameras": [barn]}
    ask("PUT", "/tasks", [task])
    [detector] = ask("GET", "/snapshot")["detectors"]
    assert detector["cameras"].keys() == {barn}

    # The farmer opens the link in Telegram, and presses the button under the test message.
    pairing = ask("POST", "/telegram/pairings", {"token": TOKEN})
    telegram.write("/start " + pairing["url"].split("start=")[1])

    def step() -> dict:
        return ask("POST", f"/telegram/pairings/{pairing['id']}/poll")

    until(lambda: step()["step"] == "confirm", "test message")
    telegram.press(telegram.messages[-1])
    connected = until(lambda: (now := step())["step"] == "connected" and now, "chat")
    assert connected["chat"] == {"id": str(FARMER["id"]), "name": "Farmer"}

    def tell(name: str, chat: str, **more) -> None:
        recipient = {"name": name, "token": TOKEN, "chat": chat, **more}
        change = {"recipient": recipient, "received": True}
        ask("POST", "/recipients", {**change, "detectors": [detector["id"]]})

    tell("Phone", connected["chat"]["id"])
    ask("POST", "/telegram/test", {"token": TOKEN, "chat": str(GROUP["id"])})
    tell("Barn group", str(GROUP["id"]), quiet={"start": at(-60), "end": at(60)})

    # The first time, the model is downloaded and prepared.
    ask("POST", "/monitoring/start")
    until(lambda: alert(FARMER) and alert(GROUP), "alert for both", 15 * 60)
    for chat, silent in ((FARMER, "false"), (GROUP, "true")):
        got = alert(chat)
        assert (got["method"], got["video"]) == ("sendVideo", "video/mp4")
        assert got["disable_notification"] == silent

    telegram.press(alert(FARMER))
    until(lambda: ask("GET", "/recordings?stage=approved")["items"], "review")
    settings = json.loads((data / "config.json").read_text())
    assert {each["name"] for each in settings["recipients"].values()} == {
        "Phone",
        "Barn group",
    }
    ask("POST", "/monitoring/stop")
