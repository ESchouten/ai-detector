import json
from dataclasses import replace
from datetime import datetime

import numpy as np
import pytest
import requests

from aidetector.adapters.ai import Failure
from aidetector.adapters.media.event_media import EventMedia
from aidetector.adapters.vlm import VlmUnavailable, VlmValidator, run_check
from aidetector.configuration.detectors import VLMConfig
from aidetector.configuration.services import AiConnectionConfig
from aidetector.configuration.settings import Config
from aidetector.domain.models import DetectionEvent, Observation, ValidationStatus
from tests.support.ai import replying, said
from tests.support.settings import watching

YES, NO = said('{"detected": true}'), said('{"detected": false}')


@pytest.fixture
def event():
    observation = Observation(
        datetime(2026, 1, 1), np.zeros((24, 32, 3), dtype=np.uint8), {"cow": 0.9}
    )
    return DetectionEvent("camera", (observation,))


def asking(model="openai/model", strategy="IMAGE", **question):
    return (
        VLMConfig(prompt="Detect?", strategy=strategy, **question),
        AiConnectionConfig(model=model, key="test-key"),
    )


def models(asked):
    return [request["json"]["model"] for _, request in asked]


def content(asked):
    [message] = asked[0][1]["json"]["messages"]
    return message["content"]


@pytest.mark.parametrize(
    ("reply", "status"),
    [(YES, ValidationStatus.APPROVED), (NO, ValidationStatus.REJECTED)],
)
def test_one_answer_decides(event, monkeypatch, reply, status):
    asked = replying(monkeypatch, reply)
    questions = (asking(("openai/first", "openai/second"), timeout=7),)
    assert VlmValidator(questions, EventMedia()).validate(event).status is status
    # Also a no: it is not asked again elsewhere.
    assert models(asked) == ["first"]
    assert asked[0][1]["timeout"] == 7
    text, picture = content(asked)
    assert text["text"] == "Detect?"
    assert picture["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_a_video_that_cannot_be_made_leaves_the_next_question(event, monkeypatch):
    def unavailable():
        raise RuntimeError("No ffmpeg exe could be found")

    monkeypatch.setattr("aidetector.adapters.media.video.get_ffmpeg_exe", unavailable)
    asked = replying(monkeypatch, YES)
    video = asking(("openai/one", "openai/two"), "VIDEO")
    validator = VlmValidator((video, asking("openai/image")), EventMedia())
    assert validator.validate(event).status is ValidationStatus.APPROVED
    assert models(asked) == ["image"]
    with pytest.raises(VlmUnavailable, match=Failure.MEDIA):
        VlmValidator((video,), EventMedia()).validate(event)


@pytest.mark.parametrize("reply", [said("bad JSON"), (401, {})])
def test_a_model_without_an_answer_leaves_the_next(event, monkeypatch, reply):
    asked = replying(monkeypatch, reply, YES)
    questions = (asking(("openai/first", "openai/second"), attempts=3),)
    answer = VlmValidator(questions, EventMedia()).validate(event)
    assert answer.status is ValidationStatus.APPROVED
    assert models(asked) == ["first", "second"]


def test_a_service_that_is_away_is_asked_again_a_few_times(event, monkeypatch, caplog):
    waits = []
    monkeypatch.setattr("aidetector.adapters.vlm.sleep", waits.append)
    asked = replying(monkeypatch, requests.ConnectionError("private-key"))
    with pytest.raises(VlmUnavailable) as raised:
        VlmValidator((asking(attempts=3),), EventMedia()).validate(event)
    assert len(asked) == 3
    assert waits == [1, 2]
    assert raised.value.failures == (Failure.UNREACHABLE,)
    assert Failure.UNREACHABLE in caplog.text
    assert "private-key" not in str(raised.value) + caplog.text


@pytest.mark.parametrize("status", [429, 503])
def test_connections_follow_each_other(event, monkeypatch, status):
    asked = replying(monkeypatch, (status, {}), (status, {}), YES)
    question = {"prompt": "Check?", "strategy": "IMAGE", "attempts": 1}
    settings = watching(
        "video.mp4",
        vlm=[
            question,
            question | {"connection": "primary"},
            question | {"connection": "backup"},
        ],
    )
    settings["ai_connections"] = {
        "primary": {
            "model": ["openai/first", "openai/second"],
            "key": "primary-key",
        },
        "backup": {"model": "openai/backup", "key": "backup-key"},
        "unused": {"model": "openai/unused"},
    }
    config = Config.model_validate(settings)
    # The first question has nobody to ask yet, so it waits.
    questions = config.questions(config.detectors["detector-1"])
    answer = VlmValidator(questions, EventMedia()).validate(event)
    assert answer.status is ValidationStatus.APPROVED
    assert models(asked) == ["first", "second", "backup"]
    assert [request["headers"]["Authorization"] for _, request in asked] == [
        "Bearer primary-key",
        "Bearer primary-key",
        "Bearer backup-key",
    ]


def test_a_class_can_have_a_question_of_its_own(event, monkeypatch):
    asked = replying(monkeypatch, YES, YES)
    general, tail = asking("openai/general"), asking("openai/tail", classes=["tail_up"])
    [best] = event.observations
    raised = replace(event, observations=(replace(best, confidence={"tail_up": 0.8}),))
    both = VlmValidator((general, tail), EventMedia())
    assert both.validate(raised).status is ValidationStatus.APPROVED
    assert both.validate(event).status is ValidationStatus.APPROVED
    assert models(asked) == ["tail", "general"]
    only = VlmValidator((tail,), EventMedia())
    assert only.validate(event).status is ValidationStatus.UNVALIDATED


def test_one_confirmed_sign_is_enough(event, monkeypatch):
    [best] = event.observations
    signs = {"waterbag": 0.7, "legs": 0.8, "head": 0.7}
    birth = replace(event, observations=(replace(best, confidence=signs),))
    questions = (
        asking("openai/bag", classes=["waterbag"]),
        asking("openai/bag-backup", classes=["waterbag"], attempts=1),
        asking("openai/calf", classes=["calf"]),
        asking("openai/coming", classes=["legs", "head"]),
        asking("openai/general"),
    )
    validator = VlmValidator(questions, EventMedia())

    asked = replying(monkeypatch, NO, YES)
    assert validator.validate(birth).status is ValidationStatus.APPROVED
    assert models(asked) == ["bag", "coming"]
    asked = replying(monkeypatch, NO)
    assert validator.validate(birth).status is ValidationStatus.REJECTED
    assert models(asked) == ["bag", "coming"]
    # Without an answer about each sign, nobody can say that it is a false alarm.
    asked = replying(monkeypatch, NO, (401, {}))
    with pytest.raises(VlmUnavailable, match=Failure.KEY):
        validator.validate(birth)

    # A class without a question of its own is asked about as before.
    other = replace(best, confidence={"waterbag": 0.7, "cow": 0.9})
    asked = replying(monkeypatch, NO, YES)
    assert (
        validator.validate(replace(event, observations=(other,))).status
        is ValidationStatus.APPROVED
    )
    assert models(asked) == ["bag", "general"]


def test_a_question_can_go_with_a_video(event, monkeypatch):
    asked = replying(monkeypatch, YES)
    answer = VlmValidator((asking(strategy="VIDEO"),), EventMedia()).validate(event)
    assert answer.status is ValidationStatus.APPROVED
    text, video = content(asked)
    assert text["text"] == "Detect?"
    assert video["video_url"]["url"].startswith("data:video/mp4;base64,")


def connection(tmp_path, **settings):
    file = tmp_path / "check.json"
    file.write_text(json.dumps(settings))
    return file


@pytest.mark.parametrize("reply, key", [(YES, "secret-token"), (YES, ""), (NO, None)])
def test_a_connection_is_checked_with_a_made_up_picture(
    tmp_path, monkeypatch, capsys, reply, key
):
    asked = replying(monkeypatch, reply)
    monkeypatch.setenv("OPENAI_API_KEY", "environment-key-must-not-be-used")
    file = connection(
        tmp_path, model="openai/vision", key=key, headers={"X-Tenant": "private"}
    )
    assert run_check(file) == 0
    authorization = {"Authorization": "Bearer secret-token"} if key else {}
    assert asked[0][1]["headers"] == authorization | {"X-Tenant": "private"}
    assert asked[0][1]["timeout"] == 20
    assert content(asked)[1]["type"] == "image_url"
    assert capsys.readouterr().out == "AI connection check passed.\n"


@pytest.mark.parametrize("failure", Failure)
def test_a_check_says_what_to_do_about_every_failure(
    tmp_path, monkeypatch, capsys, failure
):
    def unavailable(*_):
        raise VlmUnavailable([failure])

    monkeypatch.setattr(VlmValidator, "validate", unavailable)
    assert run_check(connection(tmp_path, model="openai/vision")) == 1
    reason, _, guidance = capsys.readouterr().out.partition(". ")
    assert reason.lower() == failure
    assert guidance


def test_a_check_never_repeats_the_key(tmp_path, monkeypatch, capsys):
    replying(monkeypatch, (401, {"error": "secret-token rejected"}))
    file = connection(tmp_path, model="openai/vision", key="secret-token")
    assert run_check(file) == 1
    output = capsys.readouterr()
    assert output.out == (
        "The key was refused. Check the API key and authentication headers.\n"
    )
    assert "secret-token" not in output.err


def test_what_is_no_connection_is_not_asked(tmp_path, monkeypatch, capsys):
    asked = replying(monkeypatch, YES)
    for settings in ({}, {"model": []}, {"key": "test-key"}):
        assert run_check(connection(tmp_path, **settings)) == 2
        assert "connection settings" in capsys.readouterr().out
    assert not asked


def test_a_check_passes_on_the_next_model_within_its_time(tmp_path, monkeypatch):
    asked = replying(monkeypatch, (429, {}), YES)
    file = connection(tmp_path, model=["openai/first", "openai/backup"])
    assert run_check(file) == 0
    assert models(asked) == ["first", "backup"]
    assert [request["timeout"] for _, request in asked] == [10, 10]
