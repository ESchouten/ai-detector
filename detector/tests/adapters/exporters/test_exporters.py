import json
from dataclasses import replace
from datetime import datetime
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import requests

from aidetector.adapters.exporters.metadata import event_metadata
from aidetector.adapters.exporters.telegram import TelegramExporter, Wording
from aidetector.adapters.exporters.webhook import WebhookExporter, phone_alarm
from aidetector.adapters.http import send_request
from aidetector.adapters.media import MediaError
from aidetector.adapters.media.event_media import EventMedia
from aidetector.adapters.media.images import encode_jpeg
from aidetector.application.delivery import Destination, EventDelivery
from aidetector.application.ports import DeliveryError
from aidetector.configuration.detectors import TelegramConfig, WebhookConfig
from aidetector.configuration.services import RecipientConfig
from aidetector.contract.messages import Words
from aidetector.domain.models import (
    Candidate,
    DetectionEvent,
    EventResult,
    Identification,
    Individual,
    Observation,
    ValidationResult,
    ValidationStatus,
)
from aidetector.domain.policy import Cooldown, ExportPolicy


def telegram(
    media=None,
    now=datetime.now,
    quiet=None,
    token="token",
    wording=None,
    facts=(),
    **settings,
):
    return TelegramExporter(
        TelegramConfig(recipient="farmer", **settings),
        RecipientConfig(token=token, chat="chat", quiet=quiet),
        media or EventMedia(),
        wording or Wording(),
        facts,
        now,
    )


NAMED = Identification(
    (
        Individual(
            1,
            "cow",
            "cow",
            "0" * 32,
            (Candidate("412", 0.8),),
            recognised=True,
        ),
    )
)


@pytest.fixture
def result():
    observation = Observation(
        datetime(2026, 1, 1), np.zeros((24, 32, 3), dtype=np.uint8), {"cow": 0.9}
    )
    return EventResult(
        DetectionEvent("camera", (observation,)),
        ValidationResult(ValidationStatus.UNVALIDATED),
        id="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        detector="detector-1",
    )


@pytest.fixture
def requests_sent(monkeypatch):
    calls = []

    def request(method, url, **kwargs):
        calls.append((method, url, kwargs))
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(
            {"ok": True, "result": [{"message_id": 42}]}
        ).encode()
        return response

    monkeypatch.setattr(requests, "request", request)
    return calls


@pytest.mark.parametrize(
    "options",
    [
        {"data_type": "none"},
        {"data_type": "base64", "include_image": True, "body": "Kälber"},
    ],
)
def test_webhook_without_data_or_with_a_fixed_body_sends_no_event_payload(
    result, requests_sent, options
):
    config = WebhookConfig(url="https://example.test", **options)
    WebhookExporter(config, EventMedia()).export(result)
    [(_, _, request)] = requests_sent
    # A text body is sent as UTF-8, so names like "Kälber" arrive intact.
    assert request["data"] == (config.body and config.body.encode())
    assert request["json"] is None
    assert request["files"] is None
    assert request["timeout"] == 30


def test_webhook_base64_includes_metadata_and_selected_media(result, requests_sent):
    exporter = WebhookExporter(
        WebhookConfig(
            url="https://example.test",
            data_type="base64",
            include_image=True,
            token="secret",
            headers={"X-Test": "value"},
        ),
        EventMedia(),
    )
    exporter.export(result)
    request = requests_sent[0][2]
    assert request["json"]["confidence"] == 0.9
    assert request["json"]["validated"] is None
    assert request["json"]["image"].startswith("/9j/")
    assert "crop" not in request["json"]
    assert request["headers"] == {"X-Test": "value", "Authorization": "secret"}


def test_a_webhook_is_told_what_the_recording_says(result, requests_sent):
    WebhookExporter(
        WebhookConfig(url="https://example.test", data_type="base64"), EventMedia()
    ).export(result)
    told = requests_sent[0][2]["json"]
    recorded = event_metadata(result, "2026-01-01T00-00-00").model_dump(mode="json")
    # `crop` is the name of a picture in a webhook.
    del recorded["crop"]
    assert told == recorded | {"timestamp": "2026-01-01T00:00:00"}
    assert told["detector"] == "detector-1"
    assert told["camera"] == "camera"


def test_webhook_multipart_uses_matching_file_names(result, requests_sent):
    result = replace(result, identification=NAMED)
    exporter = WebhookExporter(
        WebhookConfig(
            url="https://example.test", include_image=True, include_plot=True
        ),
        EventMedia(),
    )
    exporter.export(result)
    request = requests_sent[0][2]
    assert set(request["files"]) == {"image", "photo"}
    assert request["files"]["image"][2] == "image/jpeg"
    form = request["data"]
    assert form["confidence"] == 0.9
    # What has parts is JSON in a form.
    assert json.loads(form["individuals"])[0]["name"] == "412"


@pytest.mark.parametrize(
    "options, method, names",
    [
        ({"include_video": False}, "sendMessage", set()),
        ({"include_video": False, "include_image": True}, "sendPhoto", {"photo"}),
        ({"include_video": True}, "sendVideo", {"video"}),
        (
            {"include_video": True, "include_image": True},
            "sendMediaGroup",
            {"image", "video"},
        ),
    ],
)
def test_telegram_selects_message_single_media_or_album(
    result, requests_sent, monkeypatch, options, method, names
):
    monkeypatch.setattr(
        "aidetector.adapters.media.event_media.encode_video", lambda *a, **kw: b"mp4"
    )
    exporter = telegram(**options)
    exporter.export(result)
    _, url, request = requests_sent[0]
    assert url.endswith("/" + method)
    assert set(request["files"]) == names
    assert request["data"]["chat_id"] == "chat"
    if method == "sendMediaGroup":
        media = json.loads(request["data"]["media"])
        assert len(media) == 2
        assert media[0]["caption"].startswith("90%")
        assert {item["media"] for item in media} == {"attach://image", "attach://video"}
        assert "reply_markup" not in request["data"]
        _, review_url, review_request = requests_sent[1]
        assert review_url.endswith("/sendMessage")
        assert json.loads(review_request["data"]["reply_parameters"]) == {
            "message_id": 42
        }
        assert review_request["data"]["disable_notification"] == "true"
        request = review_request
    buttons = json.loads(request["data"]["reply_markup"])["inline_keyboard"][0]
    assert [button["callback_data"] for button in buttons] == [
        f"review:{result.id}:approved",
        f"review:{result.id}:rejected",
    ]
    assert all(len(button["callback_data"].encode()) <= 64 for button in buttons)


def test_telegram_video_is_rendered_once_and_notification_cadence_is_preserved(
    result, requests_sent, monkeypatch
):
    encodings = []

    def encode(*args, **kwargs):
        encodings.append(kwargs)
        return b"mp4"

    monkeypatch.setattr("aidetector.adapters.media.event_media.encode_video", encode)
    exporter = telegram(alert_every=2)
    exporter.export(result)
    exporter.export(result)
    assert len(encodings) == 1
    assert encodings[0]["data_max"] == 12_000_000
    assert [
        request[2]["data"]["disable_notification"] for request in requests_sent
    ] == ["true", "false"]


@pytest.mark.parametrize(
    "start, end, clock, silent",
    [
        ("22:00", "06:00", "21:59", "false"),
        ("22:00", "06:00", "22:00", "true"),
        ("22:00", "06:00", "03:30", "true"),
        ("22:00", "06:00", "06:00", "false"),
        ("12:00", "13:30", "12:45", "true"),
        ("12:00", "13:30", "13:30", "false"),
        ("08:00", "08:00", "08:00", "false"),
    ],
)
def test_telegram_alerts_arrive_without_sound_during_quiet_hours(
    result, requests_sent, start, end, clock, silent
):
    exporter = telegram(
        include_video=False,
        quiet={"start": start, "end": end},
        now=lambda: datetime.fromisoformat(f"2026-10-06T{clock}:00"),
    )
    exporter.export(result)
    assert requests_sent[0][2]["data"]["disable_notification"] == silent


@pytest.mark.parametrize(
    "body, message",
    [
        (b"not JSON", "Telegram returned an invalid response"),
        (b"{}", "Telegram returned an invalid response"),
        (b"[]", "Telegram returned an invalid response"),
        (b'{"ok": "true"}', "Telegram did not accept the message"),
        (b'{"ok": 1}', "Telegram did not accept the message"),
        (b'{"ok": false}', "Telegram did not accept the message"),
    ],
)
def test_telegram_requires_an_explicit_boolean_acceptance(
    result, monkeypatch, body, message
):
    def request(*args, **kwargs):
        response = requests.Response()
        response.status_code = 200
        response._content = body
        return response

    monkeypatch.setattr(requests, "request", request)
    exporter = telegram(include_video=False)

    with pytest.raises(DeliveryError, match=message):
        exporter.export(result)


@pytest.mark.parametrize("failure_kind", ["connection", "http_status", "acceptance"])
def test_transport_failure_keeps_independent_destinations_and_safe_diagnostics(
    result, monkeypatch, caplog, failure_kind
):
    calls = []
    telegram_url = "https://api.telegram.org/botprivate-token/sendMessage"
    webhook_url = "https://example.test/webhook"

    def request(method, url, **kwargs):
        calls.append(url)
        response = requests.Response()
        response.status_code = 200
        response._content = b'{"ok": true}'
        if url == telegram_url:
            if failure_kind == "connection":
                raise requests.ConnectionError(f"Connection failed: {url}")
            if failure_kind == "http_status":
                response.status_code = 503
            response._content = b'{"ok": false, "description": "private-token"}'
        return response

    monkeypatch.setattr(requests, "request", request)
    media = EventMedia()
    delivery = EventDelivery(
        "detector-1",
        (
            Destination(
                "telegram",
                telegram(media, token="private-token", include_video=False),
                ExportPolicy(),
            ),
            Destination(
                "webhook",
                WebhookExporter(
                    WebhookConfig(url=webhook_url, data_type="none"), media
                ),
                ExportPolicy(),
            ),
        ),
        Cooldown(),
    )

    report = delivery.deliver(result.event)

    assert calls == [telegram_url, webhook_url]
    assert report.failures == 1
    assert "Delivery to telegram failed" in caplog.text
    assert "private-token" not in caplog.text


@pytest.mark.parametrize("album", [False, True])
def test_telegram_compresses_large_photos_to_the_photo_limit(requests_sent, album):
    image = np.random.default_rng(42).integers(0, 256, (3600, 3600, 3), dtype=np.uint8)
    assert len(encode_jpeg(image, quality=90)) > 10_000_000
    observation = Observation(datetime(2026, 1, 1), image, {"cow": 0.9})
    result = EventResult(
        DetectionEvent("camera", (observation,)),
        ValidationResult(ValidationStatus.UNVALIDATED),
        id="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        detector="detector-1",
    )
    exporter = telegram(include_image=True, include_plot=album, include_video=False)
    exporter.export(result)

    _, url, request = requests_sent[0]
    assert url.endswith("/sendMediaGroup" if album else "/sendPhoto")
    assert len(request["files"]) == (2 if album else 1)
    for _, content, content_type in request["files"].values():
        assert content_type == "image/jpeg"
        assert 0 < len(content) <= 10_000_000


def test_ffmpeg_discovery_failure_is_a_delivery_error_every_time(
    result, requests_sent, monkeypatch
):
    def unavailable():
        raise RuntimeError("No ffmpeg exe could be found")

    monkeypatch.setattr("aidetector.adapters.media.video.get_ffmpeg_exe", unavailable)
    exporter = telegram()
    for _ in range(2):
        with pytest.raises(DeliveryError, match="FFmpeg is unavailable"):
            exporter.export(result)
    assert requests_sent == []


@pytest.mark.parametrize("raises", [False, True])
def test_jpeg_codec_failure_is_a_delivery_error_every_time(
    result, requests_sent, monkeypatch, raises
):
    def unavailable(*args, **kwargs):
        if raises:
            raise cv2.error("JPEG codec unavailable")
        return False, None

    monkeypatch.setattr("aidetector.adapters.media.images.cv2.imencode", unavailable)
    exporter = WebhookExporter(
        WebhookConfig(url="https://example.test", include_image=True), EventMedia()
    )
    for _ in range(2):
        with pytest.raises(DeliveryError, match="JPEG encoding failed"):
            exporter.export(result)
    assert requests_sent == []


@pytest.mark.parametrize("status", [200, 204])
def test_successful_request_returns_the_response_for_provider_validation(
    monkeypatch, status
):
    response = requests.Response()
    response.status_code = status
    monkeypatch.setattr(requests, "request", Mock(return_value=response))

    assert send_request("POST", "https://example.test", timeout=3) is response


@pytest.mark.parametrize("status", [403, 503])
def test_http_failure_reports_status_without_the_url_or_response_body(
    monkeypatch, status
):
    response = requests.Response()
    response.status_code = status
    response.url = "https://example.test/private-token"
    response._content = b"Request with secret-header was rejected"
    monkeypatch.setattr(requests, "request", Mock(return_value=response))

    with pytest.raises(DeliveryError) as failure:
        send_request(
            "POST",
            response.url,
            timeout=3,
            headers={"Authorization": "secret-header"},
        )

    assert str(failure.value) == f"HTTP request returned status {status}"


@pytest.mark.parametrize("error_type", [requests.ConnectionError, requests.Timeout])
def test_request_exception_reports_its_kind_without_credential_details(
    monkeypatch, error_type
):
    request = Mock(
        side_effect=error_type("https://example.test/private-token secret-header")
    )
    monkeypatch.setattr(requests, "request", request)

    with pytest.raises(DeliveryError) as failure:
        send_request(
            "POST",
            "https://example.test/private-token",
            timeout=3,
            headers={"Authorization": "secret-header"},
        )

    assert str(failure.value) == f"HTTP request failed ({error_type.__name__})"
    assert request.call_count == 1


@pytest.mark.parametrize(
    "identification, names",
    [
        (None, []),
        (Identification(error="disk full"), []),
        (
            Identification(
                (
                    Individual(
                        1,
                        "cow",
                        "cow",
                        "a" * 32,
                        (Candidate("412", 0.9),),
                        recognised=True,
                    ),
                    Individual(
                        2,
                        "cow",
                        "cow",
                        "b" * 32,
                        (
                            Candidate("233", 0.5),
                            Candidate("87", 0.4),
                            Candidate("15", 0.3),
                        ),
                    ),
                    Individual(3, "cow", "cow", "c" * 32, (Candidate("9", 0.2),)),
                    Individual(4, "cow", "cow", "d" * 32),
                )
            ),
            ["412", "233 / 87 / 15?", "9?"],
        ),
    ],
)
def test_telegram_caption_names_recognised_individuals_and_asks_about_others(
    result, requests_sent, identification, names
):
    exporter = telegram(include_video=False)
    exporter.export(replace(result, identification=identification))
    lines = requests_sent[0][2]["data"]["text"].splitlines()
    assert lines[:2] == ["90%", "0 s"]
    assert lines[2:] == names


def test_telegram_messages_tell_the_facts_of_each_that_an_individual_can_be(
    result, requests_sent
):
    known = {
        "412": {
            "production": "62 days in milk",
            "inseminated": "Inseminated yesterday",
        },
        "47": {"production": "Dry"},
        "36": {"production": "4 days in milk", "fertility": "Not inseminated"},
        "233": {"lactation": "Lactation 3"},
    }
    exporter = telegram(
        wording=Wording(
            words=Words(individuals={"cow": "Cow {name}"}),
            facts=lambda kind, name: known.get(name, {}) if kind == "cow" else {},
        ),
        facts=("fertility", "inseminated", "production"),
        include_video=False,
    )

    def resembling(track, *names):
        candidates = tuple(Candidate(name, 0.5) for name in names)
        return Individual(track, "cow", "cow", str(track) * 32, candidates)

    individuals = (
        *NAMED.individuals,
        resembling(2, "36"),
        resembling(3, "47", "36", "105"),
        resembling(4, "233", "47"),
    )
    exporter.export(replace(result, identification=Identification(individuals)))
    assert requests_sent[0][2]["data"]["text"].splitlines()[2:] == [
        "Cow 412 · Inseminated yesterday · 62 days in milk",
        "Cow 36? · Not inseminated · 4 days in milk",
        "Cow 47 / 36 / 105?",
        "Cow 233 / 47?",
        "47 · Dry",
        "36 · Not inseminated · 4 days in milk",
    ]


@pytest.mark.parametrize(
    ("individuals", "told"),
    [
        ((), ["Expected to calve: 412, 87"]),
        ((Individual(4, "cow", "cow", "d" * 32),), ["Expected to calve: 412, 87"]),
        (NAMED.individuals, ["412"]),
    ],
)
def test_telegram_messages_tell_whom_it_can_be_when_nobody_is_known(
    result, requests_sent, individuals, told
):
    nobody = {"detector-1": "Expected to calve: 412, 87", "detector-2": "Else: 9"}
    exporter = telegram(wording=Wording(Words(nobody=nobody)), include_video=False)
    exporter.export(replace(result, identification=Identification(individuals)))
    assert requests_sent[0][2]["data"]["text"].splitlines()[2:] == told


def test_telegram_messages_are_in_the_words_the_application_gave_last(
    result, requests_sent, monkeypatch
):
    monkeypatch.setattr(
        "aidetector.adapters.media.event_media.encode_video", lambda *a, **kw: b"mp4"
    )
    wording = Wording()
    exporter = telegram(wording=wording, include_image=True)
    wording.words = Words(question="Klopt dit?", individuals={"cow": "Koe {name}"})
    exporter.export(replace(result, identification=NAMED))
    [album, question] = [data["data"] for _, _, data in requests_sent]
    [first, *_] = json.loads(album["media"])
    assert first["caption"].splitlines()[2:] == ["Koe 412"]
    assert question["text"] == "Klopt dit?"


def test_the_phone_alarm_rings_with_a_picture_and_the_detectors_name(
    result, requests_sent
):
    alarm = phone_alarm("farm-alarm", "Kalveren & koeien")
    WebhookExporter(alarm, EventMedia()).export(result)
    [(method, url, request)] = requests_sent
    assert method == "POST"
    assert url == "https://ntfy.sh/farm-alarm?message=Kalveren+%26+koeien"
    assert request["data"].startswith(b"\xff\xd8")
    assert request["headers"]["Priority"] == "urgent"


def test_webhook_file_sends_the_first_chosen_picture_as_the_body(result, requests_sent):
    config = WebhookConfig(
        url="https://example.test",
        data_type="file",
        include_plot=True,
        include_crop=False,
        body="Calving pen",
        headers={"Priority": "urgent"},
    )
    WebhookExporter(config, EventMedia()).export(result)
    [(_, _, request)] = requests_sent
    assert request["data"].startswith(b"\xff\xd8")
    assert request["headers"] == {"Priority": "urgent", "Content-Type": "image/jpeg"}


def test_webhook_file_without_a_picture_still_sends_its_text(
    result, requests_sent, monkeypatch
):
    media = EventMedia()

    def broken(*_args, **_kwargs):
        raise MediaError("no frame")

    monkeypatch.setattr(media, "attachments", broken)
    config = WebhookConfig(
        url="https://example.test", data_type="file", include_image=True, body="Pen"
    )
    WebhookExporter(config, media).export(result)
    [(_, _, request)] = requests_sent
    assert request["data"] == b"Pen"
    assert "Content-Type" not in request["headers"]
