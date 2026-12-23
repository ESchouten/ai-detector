"""A farmer sets up Cow Catcher as the app does it, against the real server and
detector, and both Telegram recipients get the mounting the camera shows."""

import json
from datetime import datetime, timedelta
from urllib.parse import parse_qs, urlparse

import httpx

from tests.e2e.conftest import until
from tests.e2e.telegram import GROUP, PHONE

TOKEN = "123456:e2e-test-token"
MINUTE = 60


def clock(minutes: int) -> str:
    """The local time `minutes` from now, as quiet hours take it."""
    return (datetime.now() + timedelta(minutes=minutes)).strftime("%H:%M")


def test_cow_catcher_from_setup_to_an_alert_for_two_recipients(
    camera, telegram, served, reports
):
    base, data, server = served
    # The app's own requests stay on this computer, past any proxy.
    api = httpx.Client(base_url=f"{base}/api/v1", timeout=120, trust_env=False)
    try:
        # Step 1: the barn camera, by its stream address, saved once it showed a picture.
        check = api.post("/cameras/checks", json={"source": camera}).raise_for_status()
        barn = (
            api.post(
                "/cameras",
                json={"name": "Barn", "source": camera, "check": check.json()["id"]},
            )
            .raise_for_status()
            .json()["id"]
        )

        # Step 2: the camera watches for heat, which Cow Catcher does.
        tasks = api.get("/setup/tasks").raise_for_status().json()
        assert any(task["preset"] == "cow-catcher" for task in tasks)
        api.put("/setup/tasks", json=[{"preset": "cow-catcher", "cameras": [barn]}]).raise_for_status()  # fmt: skip
        [detector] = [item["id"] for item in api.get("/detectors").json()]

        # Step 3: Phone gets the alerts, connected by opening the pairing link in Telegram.
        pairing = api.post("/telegram/pairings", json={"token": TOKEN}).raise_for_status().json()  # fmt: skip
        telegram.start(TOKEN, parse_qs(urlparse(pairing["url"]).query)["start"][0])
        state = until(
            lambda: (
                (answer := api.post(f"/telegram/pairings/{pairing['id']}/poll").json())[
                    "state"
                ]
                == "matched"
                and answer
            ),
            MINUTE,
            "the pairing",
        )
        phone = {"name": "Phone", "token": TOKEN, "chat": state["chat"]["id"]}
        api.post("/recipients", json={"recipient": phone, "detectors": [detector], "received": True}).raise_for_status()  # fmt: skip

        # Monitoring starts; the first time, the model is downloaded and prepared.
        api.post("/runtime/start").raise_for_status()

        # Barn group: the same bot, its chat typed in, quiet for the next hour.
        api.post("/telegram/test", json={"token": TOKEN, "chat": str(GROUP)}).raise_for_status()  # fmt: skip
        group = {
            "name": "Barn group",
            "token": TOKEN,
            "chat": str(GROUP),
            "quiet": {"start": clock(-60), "end": clock(60)},
        }
        api.post("/recipients", json={"recipient": group, "detectors": [detector], "received": True}).raise_for_status()  # fmt: skip

        # The clip shows a mounting every time it loops.
        until(
            lambda: telegram.alerts(PHONE) and telegram.alerts(GROUP),
            15 * MINUTE,
            "both alerts",
            [server],
        )
    except BaseException:
        calls = [{"method": method, "chat": payload.get("chat_id")} for method, _, payload in telegram.calls]  # fmt: skip
        (reports / "telegram.json").write_text(json.dumps(calls, indent=2))
        (reports / "runtime.json").write_text(api.get("/runtime").text)
        raise

    settings = json.loads((data / "config.json").read_text())
    recipients = settings["recipients"]
    assert sorted(recipient["name"] for recipient in recipients.values()) == ["Barn group", "Phone"]  # fmt: skip
    [cow_catcher] = settings["detectors"].values()
    assert cow_catcher["preset"]["id"] == "cow-catcher"
    assert len(cow_catcher["exporters"]["telegram"]) == 2
    for chat, silent in ((PHONE, "false"), (GROUP, "true")):
        method, alert = telegram.alerts(chat)[0]
        assert method == "sendVideo"
        assert alert["video"]["type"] == "video/mp4"
        assert alert["disable_notification"] == silent
        assert (
            "review:" in alert["reply_markup"] and ":approved" in alert["reply_markup"]
        )
