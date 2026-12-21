import json
import logging
from datetime import datetime, timedelta
from time import monotonic, sleep

import pytest

from aidetector.adapters.individuals import agrigate as agrigate_module
from aidetector.adapters.individuals.agrigate import Agrigate, Herd
from aidetector.configuration import AgrigateConfig
from tests.support.farm_service import FarmService, allow_local_connections

NOON = datetime(2026, 10, 1, 12, 0, 0)
LONG_AGO = datetime(2026, 1, 1)


def at(second):
    return NOON + timedelta(seconds=second)


def wait_for(condition):
    deadline = monotonic() + 5
    while monotonic() < deadline:
        result = condition()
        if result:
            return result
        sleep(0.02)
    raise AssertionError("Agrigate was not followed")


@pytest.fixture(autouse=True)
def local_network(monkeypatch):
    allow_local_connections(monkeypatch)


@pytest.fixture
def farm():
    service = FarmService()
    with service.serving():
        yield service


def test_a_place_names_who_it_identified_last_by_its_name_or_its_id(farm):
    farm.happen("identified", "73", at(0))
    farm.happen("identified", "412", at(60))
    farm.happen("identified", "15", at(30), place=("10.4.1.102", "Robot 2"))
    agrigate = Agrigate(AgrigateConfig(url=farm.url))
    with agrigate.following():
        wait_for(lambda: agrigate.named("Robot 2", LONG_AGO, at(90)))
        assert agrigate.named("robot 1", LONG_AGO, at(90)) == "412"
        assert agrigate.named("10.4.1.101", LONG_AGO, at(59)) == "73"
        assert agrigate.named("Robot 1", at(0), at(59)) is None
        assert agrigate.named("Robot 2", LONG_AGO, at(90)) == "15"
        assert agrigate.named("Robot 3", LONG_AGO, at(90)) is None

        # What happens later is heard as it happens, asked for after what is known.
        farm.happen("identified", "87", at(120))
        assert wait_for(lambda: agrigate.named("Robot 1", at(60), at(120))) == "87"
    assert farm.asked[:2] == [0, 3]


def test_a_place_is_busy_from_the_start_of_a_visit_until_its_end(farm):
    farm.happen("identified", "73", at(0))
    farm.happen("visitStarted", "73", at(10))
    farm.happen("visitEnded", "73", at(400))
    farm.happen("identified", "412", at(430))
    farm.happen("refused", "412", at(431))
    farm.happen("visitStarted", "15", at(500))
    agrigate = Agrigate(AgrigateConfig(url=farm.url))
    with agrigate.following():
        wait_for(lambda: agrigate.serving("Robot 1", at(500)))
        assert not agrigate.serving("Robot 1", at(5))
        assert agrigate.serving("Robot 1", at(10))
        assert agrigate.serving("Robot 1", at(397))
        # The end may be told a little after the pictures show it.
        assert not agrigate.serving("Robot 1", at(398))
        assert not agrigate.serving("Robot 1", at(431))
        # A visit whose end was never told is over after twenty minutes.
        assert agrigate.serving("Robot 1", at(500 + 19 * 60))
        assert not agrigate.serving("Robot 1", at(500 + 20 * 60))
        # The place names whoever its last word was about.
        assert agrigate.named("Robot 1", LONG_AGO, at(420)) == "73"
        assert agrigate.named("Robot 1", LONG_AGO, at(499)) == "412"
        # It let out the one it served and the one it refused.
        assert agrigate.left("Robot 1", LONG_AGO) == [
            (at(400), "73", "visitEnded"),
            (at(431), "412", "refused"),
        ]
        assert agrigate.left("Robot 1", at(400)) == [(at(431), "412", "refused")]


def test_the_token_is_sent_and_a_refusal_is_told_once_without_it(caplog, monkeypatch):
    monkeypatch.setattr(agrigate_module, "RETRY", 0.01)
    caplog.set_level(logging.INFO)
    farm = FarmService(token="farm-secret")
    with farm.serving():
        farm.happen("identified", "73", at(0))
        refused = Agrigate(AgrigateConfig(url=farm.url, token="other"))
        with refused.following():
            wait_for(lambda: "it refuses the token" in caplog.text)
        assert refused.named("Robot 1", LONG_AGO, at(1)) is None
        allowed = Agrigate(AgrigateConfig(url=farm.url, token="farm-secret"))
        with allowed.following():
            assert wait_for(lambda: allowed.named("Robot 1", LONG_AGO, at(1))) == "73"
    assert caplog.text.count("it refuses the token") == 1
    assert "farm-secret" not in caplog.text and "other" not in caplog.text


def test_a_farm_service_that_is_away_is_asked_again_until_it_answers(
    caplog, monkeypatch
):
    monkeypatch.setattr(agrigate_module, "RETRY", 0.01)
    caplog.set_level(logging.INFO)
    farm = FarmService()
    with farm.serving():
        url = farm.url
    agrigate = Agrigate(AgrigateConfig(url=url))
    with agrigate.following():
        wait_for(lambda: "Agrigate does not say who is where" in caplog.text)
        assert url not in caplog.text
        farm = FarmService()
        farm.happen("identified", "73", at(0))
        with farm.serving(int(url.rsplit(":", 1)[1])):
            assert wait_for(lambda: agrigate.named("Robot 1", LONG_AGO, at(1))) == "73"
            # Before the service closes: its going away is told once more.
            wait_for(lambda: "Agrigate answers again" in caplog.text)
            assert caplog.text.count("Agrigate does not say who is where") == 1


def test_a_farm_service_started_again_is_followed_from_its_beginning(farm):
    farm.happen("identified", "73", at(0))
    farm.happen("identified", "412", at(60))
    agrigate = Agrigate(AgrigateConfig(url=farm.url))
    with agrigate.following():
        wait_for(lambda: agrigate.named("Robot 1", LONG_AGO, at(90)))
        farm.start_again()
        farm.happen("identified", "87", at(120))
        assert wait_for(lambda: agrigate.named("Robot 1", at(60), at(120))) == "87"


def test_what_a_place_said_over_an_hour_ago_is_forgotten(farm):
    farm.happen("identified", "73", at(0))
    farm.happen("identified", "412", at(3601))
    agrigate = Agrigate(AgrigateConfig(url=farm.url))
    with agrigate.following():
        wait_for(lambda: agrigate.named("Robot 1", LONG_AGO, at(3700)))
        assert agrigate.named("Robot 1", LONG_AGO, at(3600)) is None


def test_it_tells_when_a_place_identified_the_next(farm):
    farm.happen("identified", "73", at(0))
    farm.happen("refused", "73", at(1))
    farm.happen("identified", "412", at(60))
    farm.happen("identified", "15", at(30), place=("10.4.1.102", "Robot 2"))
    agrigate = Agrigate(AgrigateConfig(url=farm.url))
    with agrigate.following():
        assert wait_for(lambda: agrigate.identified("Robot 2", LONG_AGO)) == at(30)
        assert agrigate.identified("Robot 1", at(1)) == at(60)
        assert agrigate.identified("robot 1", LONG_AGO) == at(0)
        assert agrigate.identified("Robot 1", at(60)) is None


def test_out_of_order_events_are_kept_oldest_first(farm):
    farm.happen("visitEnded", "412", at(120))
    farm.happen("refused", "73", at(60))
    farm.happen("identified", "15", at(30))
    agrigate = Agrigate(AgrigateConfig(url=farm.url))
    with agrigate.following():
        wait_for(lambda: len(agrigate.left("Robot 1", LONG_AGO)) == 2)
        assert agrigate.left("Robot 1", LONG_AGO) == [
            (at(60), "73", "refused"),
            (at(120), "412", "visitEnded"),
        ]
        assert agrigate.identified("Robot 1", LONG_AGO) == at(30)


def test_unnamed_departures_are_included_in_left_in_order(farm):
    farm.happen("visitEnded", "73", at(10))
    farm.happen("visitEnded", "", at(50))
    farm.happen("refused", "", at(80))
    farm.happen("visitEnded", "412", at(120))
    agrigate = Agrigate(AgrigateConfig(url=farm.url))
    with agrigate.following():
        wait_for(lambda: len(agrigate.left("Robot 1", LONG_AGO)) == 4)
        assert agrigate.left("Robot 1", LONG_AGO) == [
            (at(10), "73", "visitEnded"),
            (at(50), "", "visitEnded"),
            (at(80), "", "refused"),
            (at(120), "412", "visitEnded"),
        ]
        # Unnamed events do not count as named identifications.
        assert agrigate.named("Robot 1", at(10), at(100)) is None


def test_events_are_journalled_with_receive_time_and_places_logged_once(
    farm, tmp_path, caplog
):
    caplog.set_level(logging.INFO)
    farm.happen("identified", "73", at(0), place=("10.4.1.101", "Robot 1"))
    farm.happen("visitEnded", "73", at(60), place=("10.4.1.101", "Robot 1"))
    farm.happen("identified", "15", at(30), place=("gate-1", "Selection Gate"))
    agrigate = Agrigate(
        AgrigateConfig(url=farm.url, token="farm-secret"),
        log_directory=tmp_path,
    )
    with agrigate.following():
        wait_for(lambda: agrigate.named("Selection Gate", LONG_AGO, at(90)) == "15")
    log_file = tmp_path / agrigate_module.EVENT_LOG_FILE
    lines = [
        json.loads(line)
        for line in log_file.read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert len(lines) == 3
    assert [line["kind"] for line in lines] == [
        "identified",
        "visitEnded",
        "identified",
    ]
    assert lines[0]["place"] == {
        "id": "10.4.1.101",
        "name": "Robot 1",
        "kind": "milkingRobot",
    }
    assert lines[0]["animal"] == {"number": "73", "name": ""}
    assert "responder" not in lines[0]["animal"]
    assert isinstance(lines[0]["received"], int) and lines[0]["received"] > 0
    assert "farm-secret" not in log_file.read_text(encoding="utf-8")
    # Each newly seen place is logged once at INFO.
    assert caplog.text.count("Agrigate reports place Robot 1") == 1
    assert caplog.text.count("Agrigate reports place Selection Gate") == 1
    # Written JSONL replays directly back into Agrigate._heard().
    replayed = Agrigate(AgrigateConfig(url=farm.url))
    replayed._heard(lines)
    assert replayed.left("Robot 1", LONG_AGO) == [(at(60), "73", "visitEnded")]
    assert replayed.named("Selection Gate", LONG_AGO, at(90)) == "15"


def test_event_log_rotates_and_io_errors_do_not_break_polling(tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    config = AgrigateConfig(url="http://127.0.0.1:1")
    agrigate = Agrigate(config, log_directory=tmp_path, log_max_bytes=120)
    for seq in range(1, 5):
        agrigate._heard(
            [
                {
                    "seq": seq,
                    "time": round(at(seq * 10).timestamp() * 1000),
                    "kind": "visitEnded",
                    "place": {"id": "10.4.1.101", "name": "Robot 1"},
                    "animal": {
                        "number": str(seq),
                        "name": "",
                        "lifeNumber": "PRIVATE-ID",
                    },
                }
            ]
        )
    active = tmp_path / agrigate_module.EVENT_LOG_FILE
    rotated = tmp_path / agrigate_module.EVENT_LOG_ROTATED
    assert active.exists() and rotated.exists()
    combined = active.read_text(encoding="utf-8") + rotated.read_text(encoding="utf-8")
    assert "PRIVATE-ID" not in combined

    # A broken log path (file where a directory is expected) logs once and still records in memory.
    blocked = tmp_path / "not-a-dir"
    blocked.write_text("file", encoding="utf-8")
    failing = Agrigate(config, log_directory=blocked)
    event = {
        "seq": 1,
        "time": round(at(10).timestamp() * 1000),
        "kind": "visitEnded",
        "place": {"id": "10.4.1.101", "name": "Robot 1"},
        "animal": {"number": "73"},
    }
    failing._heard([event])
    failing._heard([event])
    assert failing.left("Robot 1", LONG_AGO) == [
        (at(10), "73", "visitEnded"),
        (at(10), "73", "visitEnded"),
    ]
    assert caplog.text.count("Cannot write Agrigate log") == 1


def animal(number, life="", work=""):
    return {"number": number, "lifeNumber": life, "workNumber": work, "name": ""}


def test_a_read_is_the_animal_whose_work_or_life_number_carries_it(farm):
    farm.animals = [
        animal("45", "NL 673122467 5"),
        animal("87", "NL 673129031 2", work="7"),
        animal("15", "NL 100003300 1"),
        animal("16", "NL 200003300 8"),
        animal("", "NL 673125555 5"),
    ]
    herd = Herd(AgrigateConfig(url=farm.url))

    # The four digits before the check digit, or more of them, and a work number.
    assert herd.named("2467") == "45"
    assert herd.named("122467") == "45"
    assert herd.named("7") == "87"
    assert herd.named("9031") == "87"
    # Not her check digit, too little of her life number, another animal's
    # number, two animals' tag, or an animal without a number.
    assert herd.named("4675") is None
    assert herd.named("467") is None
    assert herd.named("45") is None
    assert herd.named("3300") is None
    assert herd.named("5555") is None
    assert farm.herd_asked == 1


def test_the_herd_is_asked_for_again_when_it_is_old(farm, monkeypatch):
    monkeypatch.setattr(agrigate_module, "HERD_KEPT", 0)
    farm.animals = [animal("45", "NL 673122467 5")]
    herd = Herd(AgrigateConfig(url=farm.url))
    assert herd.named("9031") is None

    farm.animals.append(animal("87", "NL 673129031 2"))

    assert herd.named("9031") == "87"


def test_a_herd_that_is_not_told_is_reported_once_and_the_last_one_stands(
    monkeypatch, caplog
):
    service = FarmService(token="secret")
    service.animals = [animal("45", "NL 673122467 5")]
    monkeypatch.setattr(agrigate_module, "HERD_KEPT", 0)
    monkeypatch.setattr(agrigate_module, "HERD_RETRY", 0)
    with service.serving(), caplog.at_level(logging.INFO):
        herd = Herd(AgrigateConfig(url=service.url, token="secret"))
        assert herd.named("2467") == "45"
        service.token = "another"
        assert herd.named("2467") == "45"
        assert herd.named("2467") == "45"
        service.token = "secret"
        assert herd.named("2467") == "45"

    messages = [record.getMessage() for record in caplog.records]
    assert [message.split(" (")[0] for message in messages] == [
        "Agrigate knows 1 animals in the herd",
        "Agrigate does not say who is in the herd",
        "Agrigate knows 1 animals in the herd",
    ]
    assert "it refuses the token" in messages[1]
    assert "secret" not in caplog.text and service.url not in caplog.text
