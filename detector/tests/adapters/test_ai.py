"""How AI services are asked, and what counts as an answer."""

import base64

import pytest
import requests

from aidetector.adapters.ai import JPEG, MP4, Failure, Media, NoAnswer, ask
from aidetector.configuration.services import AiConnectionConfig
from tests.support.ai import decided, generated, replying, said

PICTURE, CLIP = Media(JPEG, b"a picture"), Media(MP4, b"a clip")
SCHEMA = {
    "type": "object",
    "title": "_Answer",
    "properties": {"detected": {"title": "Detected", "type": "boolean"}},
    "required": ["detected"],
    "additionalProperties": False,
}


def encoded(media):
    return base64.b64encode(media.content).decode()


def asked(model, media=PICTURE, **connection):
    settings = AiConnectionConfig(model=model, **connection)
    return ask(settings, model, "Is a cow there?", media, 7)


def test_gemini_is_asked_in_its_own_way_with_the_video(monkeypatch):
    requests_ = replying(monkeypatch, generated('{"detected": true}'))
    assert asked("gemini/gemini-x-flash", CLIP, key="farm", headers={"X-A": "b"})
    [(url, request)] = requests_
    assert url == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-x-flash:generateContent"
    )
    assert request["headers"] == {"x-goog-api-key": "farm", "X-A": "b"}
    assert request["timeout"] == 7
    assert request["json"] == {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": "Is a cow there?"},
                    {"inlineData": {"mimeType": MP4, "data": encoded(CLIP)}},
                ],
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseJsonSchema": SCHEMA,
        },
    }


@pytest.mark.parametrize(("media", "kind"), [(PICTURE, "image"), (CLIP, "video")])
def test_gemini_decision_is_asked_for_a_probability(monkeypatch, media, kind):
    requests_ = replying(monkeypatch, decided(0.93), decided(0.5), decided(0.49))
    model = "gemini/gemini-decision-x"
    assert [asked(model, media, key="farm") for _ in range(3)] == [True, True, False]
    url, request = requests_[0]
    assert url == "https://generativelanguage.googleapis.com/v1beta/decisions"
    assert request["headers"] == {"x-goog-api-key": "farm"}
    assert request["json"] == {
        "model": "gemini-decision-x",
        "input": [{"type": kind, "data": encoded(media), "mime_type": media.type}],
        "questions": {
            "detected": {"type": "noul", "instructions": "Is a cow there?"},
        },
    }


@pytest.mark.parametrize(
    ("media", "part"), [(PICTURE, "image_url"), (CLIP, "video_url")]
)
def test_every_other_service_is_asked_as_openai_is(monkeypatch, media, part):
    requests_ = replying(monkeypatch, said('{"detected": false}'))
    assert not asked("openai/vision", media, key="farm")
    [(url, request)] = requests_
    assert url == "https://api.openai.com/v1/chat/completions"
    assert request["headers"] == {"Authorization": "Bearer farm"}
    data = f"data:{media.type};base64,{encoded(media)}"
    assert request["json"] == {
        "model": "vision",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Is a cow there?"},
                    {"type": part, part: {"url": data}},
                ],
            }
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "answer", "strict": True, "schema": SCHEMA},
        },
    }


@pytest.mark.parametrize(
    ("model", "url", "address", "name"),
    [
        ("openrouter/google/gem", None, "https://openrouter.ai/api/v1", "google/gem"),
        ("ollama/llava", None, "http://localhost:11434/v1", "llava"),
        ("openai/Qwen/VL", "http://farm:8000/v1/", "http://farm:8000/v1", "Qwen/VL"),
        # One that begins with no service's name goes as it is.
        ("Qwen/VL", "http://farm:8000/v1", "http://farm:8000/v1", "Qwen/VL"),
    ],
)
def test_a_models_name_says_where_it_is_unless_the_connection_does(
    monkeypatch, model, url, address, name
):
    requests_ = replying(monkeypatch, said('{"detected": true}'))
    assert asked(model, url=url)
    [(asked_at, request)] = requests_
    assert asked_at == f"{address}/chat/completions"
    assert request["json"]["model"] == name
    # A service on one's own computer asks for no key.
    assert request["headers"] == {}


def test_a_key_is_never_sent_to_a_guessed_address(monkeypatch):
    requests_ = replying(monkeypatch, said('{"detected": true}'))
    with pytest.raises(NoAnswer, match=Failure.MISSING):
        asked("elsewhere/vision", key="farm")
    assert not requests_


def test_gemini_can_be_reached_elsewhere_and_thinks_aloud(monkeypatch):
    thinking = [
        {"text": "A cow, I think.", "thought": True},
        {"text": '{"detected":'},
        {"text": " true}"},
    ]
    requests_ = replying(
        monkeypatch, {"candidates": [{"content": {"parts": thinking}}]}
    )
    assert asked("gemini/x", url="https://proxy.example/v1beta")
    assert requests_[0][0] == "https://proxy.example/v1beta/models/x:generateContent"


@pytest.mark.parametrize(
    "text",
    [
        '{"detected": "false"}',
        '{"detected": 1}',
        '{"detected": null}',
        "{}",
        '{"detected": true, "unexpected": 1}',
        "yes",
        None,
    ],
)
@pytest.mark.parametrize("model", ["gemini/x", "openai/x"])
def test_only_one_boolean_is_an_answer(monkeypatch, model, text):
    replying(monkeypatch, (generated if model == "gemini/x" else said)(text))
    with pytest.raises(NoAnswer, match=Failure.ANSWER):
        asked(model)


@pytest.mark.parametrize(
    "reply",
    [{}, {"candidates": []}, {"choices": []}, {"answers": {}}, decided(None), [], "<"],
)
@pytest.mark.parametrize("model", ["gemini/x", "gemini/gemini-decision-x", "openai/x"])
def test_a_reply_without_an_answer_is_none(monkeypatch, model, reply):
    replying(monkeypatch, reply)
    with pytest.raises(NoAnswer, match=Failure.ANSWER):
        asked(model)


INVALID_KEY = {
    "error": {
        "code": 400,
        "message": "API key not valid. Please pass a valid API key.",
        "status": "INVALID_ARGUMENT",
        "details": [{"reason": "API_KEY_INVALID"}],
    }
}


@pytest.mark.parametrize(
    ("reply", "failure", "passes"),
    [
        ((400, INVALID_KEY), Failure.KEY, False),
        ((400, {"error": "No structured answers"}), Failure.REJECTED, False),
        ((401, {"error": "farm-secret is wrong"}), Failure.KEY, False),
        ((402, {}), Failure.LIMIT, True),
        ((403, {}), Failure.FORBIDDEN, False),
        ((404, {}), Failure.MISSING, False),
        ((422, {}), Failure.REJECTED, False),
        ((429, {}), Failure.LIMIT, True),
        ((500, {}), Failure.BUSY, True),
        ((503, {}), Failure.BUSY, True),
        ((504, {}), Failure.LATE, True),
        (requests.ReadTimeout("farm-secret"), Failure.LATE, True),
        (requests.ConnectionError("farm-secret"), Failure.UNREACHABLE, True),
    ],
)
def test_why_there_is_no_answer_is_told_without_the_services_words(
    monkeypatch, reply, failure, passes
):
    replying(monkeypatch, reply)
    with pytest.raises(NoAnswer) as raised:
        asked("gemini/x", key="farm-secret")
    assert raised.value.failure is failure
    assert failure.passes is passes
    assert "farm-secret" not in str(raised.value)
