"""When each camera was really watched."""

import json
from datetime import datetime

from aidetector.server.history import WatchHistory


def at(day, hour, minute=0, second=0):
    """Local times, as the files are kept by this computer's calendar days."""
    return datetime(2026, 10, day, hour, minute, second).astimezone()


def shape(stretches):
    return [(s.since, s.until, s.state) for s in stretches or []]


def test_a_state_lasts_until_the_next_change_and_only_changes_are_written(tmp_path):
    history = WatchHistory(tmp_path)
    history.start()
    history.sample({"barn": "connecting"}, at(6, 8))
    history.sample({"barn": "watched"}, at(6, 8, 0, 10))
    history.sample({"barn": "watched"}, at(6, 9))
    history.sample({"barn": "offline"}, at(6, 10))
    history.sample({"barn": "offline"}, at(6, 10, 30))
    assert shape(history.read(at(6, 0), at(6, 23))["barn"]) == [
        (at(6, 8), at(6, 8, 0, 10), "connecting"),
        (at(6, 8, 0, 10), at(6, 10), "watched"),
        # The last state lasts until the server was last seen running.
        (at(6, 10), at(6, 10, 30), "offline"),
    ]
    assert len((tmp_path / "2026-10-06.jsonl").read_text().splitlines()) == 3


def test_time_the_server_did_not_run_is_not_counted_as_watched(tmp_path):
    before = WatchHistory(tmp_path)
    assert before.start() is None
    before.sample({"barn": "watched"}, at(6, 8))
    before.sample({"barn": "watched"}, at(6, 9))
    # The computer was switched off at nine and started again at eleven.
    after = WatchHistory(tmp_path)
    assert after.start() == at(6, 9)
    after.sample({"barn": "watched"}, at(6, 11))
    after.sample({"barn": "watched"}, at(6, 12))
    assert shape(after.read(at(6, 0), at(6, 23))["barn"]) == [
        (at(6, 8), at(6, 9), "watched"),
        (at(6, 9), at(6, 11), "stopped"),
        (at(6, 11), at(6, 12), "watched"),
    ]


def test_files_damaged_by_a_power_cut_do_not_end_the_history(tmp_path):
    def line(hour, state):
        return json.dumps(
            {"at": at(6, hour).isoformat(), "camera": "barn", "state": state}
        )

    # A line cut short between two whole ones, and the file of the last moment left empty.
    (tmp_path / "2026-10-06.jsonl").write_text(
        "\n".join([line(8, "watched"), '{"at":"2026-10-06T0', line(10, "offline"), ""])
    )
    (tmp_path / "alive").write_text("")
    history = WatchHistory(tmp_path)
    assert history.start() is None
    history.sample({"barn": "watched"}, at(6, 11))
    assert shape(history.read(at(6, 0), at(6, 23))["barn"]) == [
        (at(6, 8), at(6, 10), "watched"),
        (at(6, 10), at(6, 11), "offline"),
    ]


def test_a_state_goes_on_past_midnight_and_each_day_reads_by_itself(tmp_path):
    history = WatchHistory(tmp_path)
    history.start()
    history.sample({"barn": "watched"}, at(6, 22))
    history.sample({"barn": "watched"}, at(7, 2))
    assert shape(history.read(at(6, 20), at(7, 6))["barn"]) == [
        (at(6, 22), at(7, 2), "watched")
    ]
    assert shape(history.read(at(7, 1), at(7, 6))["barn"]) == [
        (at(7, 1), at(7, 2), "watched")
    ]


def test_a_removed_camera_stops_and_days_older_than_thirty_are_deleted(tmp_path):
    (tmp_path / "2026-08-01.jsonl").write_text("")
    history = WatchHistory(tmp_path)
    history.start()
    history.sample({"barn": "watched", "pen": "watched"}, at(6, 8))
    history.sample({"barn": "watched"}, at(6, 9))
    history.sample({"barn": "watched"}, at(6, 10))
    assert shape(history.read(at(6, 0), at(6, 23))["pen"]) == [
        (at(6, 8), at(6, 9), "watched"),
        (at(6, 9), at(6, 10), "stopped"),
    ]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["2026-10-06.jsonl", "alive"]


def test_the_app_asks_for_the_last_hour_day_or_week_and_nothing_between(local):
    for hours in (1, 24, 168):
        answer = local.get("/api/v1/cameras/history", params={"hours": hours})
        assert answer.status_code == 200
        history = answer.json()
        since = datetime.fromisoformat(history["since"])
        until = datetime.fromisoformat(history["until"])
        assert round((until - since).total_seconds() / 3600) == hours
    assert local.get("/api/v1/cameras/history", params={"hours": 5}).status_code == 422
