"""What the server and the detector say, kept without secrets."""

from aidetector.server import logs
from aidetector.server.logs import Transcript, redact


def test_logins_keys_bot_tokens_and_pairing_codes_are_hidden():
    said = (
        "rtsp://admin:hunter22@192.168.1.10/stream "
        "http://camera/cgi?user=admin&pwd=hunter22&channel=1 "
        "https://api.telegram.org/bot123456:ABC-def_789/sendPhoto "
        "rtmp://viewer@host/live "
        "Pairing code: 123456"
    )
    assert redact(said) == (
        "rtsp://***:***@192.168.1.10/stream "
        "http://camera/cgi?user=***&pwd=***&channel=1 "
        "https://api.telegram.org/bot***/sendPhoto "
        "rtmp://***@host/live "
        "Pairing code: ***"
    )
    assert (
        redact("nothing secret, 12 cows at 10:00") == "nothing secret, 12 cows at 10:00"
    )


def test_a_transcript_keeps_the_start_and_the_latest_and_survives_reopening(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(logs, "START_LIMIT", 100)
    monkeypatch.setattr(logs, "RECENT_LIMIT", 200)
    path = tmp_path / "logs" / "detector.log"
    transcript = Transcript(path)
    transcript.begin()
    transcript.append("\x1b[32mLoading rtsp://admin:hunter22@camera/stream\x1b[0m\n")
    for line in range(100):
        transcript.append(f"frame {line}\n")
    transcript.flush()
    saved = path.read_text()
    assert (
        "Starting monitoring" in saved
        and "hunter22" not in saved
        and "\x1b" not in saved
    )
    assert "Earlier activity omitted" in saved
    assert saved.endswith("frame 99\n") and "frame 50\n" not in saved
    assert transcript.read() == saved
    # After the server restarts, the latest of what was said before is the start.
    again = Transcript(path)
    assert again.read() == saved
    again.begin(resumed=True)
    again.flush()
    assert "Resuming monitoring after the server started" in path.read_text()
    assert path.read_text().startswith(saved[-logs.START_LIMIT :])


def test_a_transcript_that_is_not_there_is_empty_and_a_new_attempt_starts_it_again(
    tmp_path,
):
    path = tmp_path / "detector.log"
    transcript = Transcript(path)
    assert transcript.read() == ""
    transcript.begin()
    transcript.append("first attempt\n")
    transcript.begin()
    transcript.flush()
    assert "first attempt" not in path.read_text()
