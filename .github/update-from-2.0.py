"""One-off: a computer with version 2.0 on it is updated to this app, and that to itself.

Preview 0.0.164 is the same program as 2.0.0.
"""

import json
import os
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

WINDOWS = os.name == "nt"
if WINDOWS:
    APP = Path(os.environ["LOCALAPPDATA"], "AIDetector")
    DATA = Path(os.environ["LOCALAPPDATA"], "AI Detector")
    PROGRAM = APP / "current/AI Detector.exe"
else:
    APP = Path("/opt/ai-detector")
    DATA = Path.home() / ".local/share/ai-detector"
RUN = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run"
PIXELS = bytes([80, 100, 120]) * 16 * 16
PICTURE = (
    b"BM"
    + struct.pack("<IHHI", 54 + len(PIXELS), 0, 0, 54)
    + struct.pack("<IiiHHIIiiII", 40, 16, 16, 1, 24, 0, len(PIXELS), 0, 0, 0, 0)
    + PIXELS
)


def say(*words, sep=" "):
    print(time.strftime("%H:%M:%S"), *words, sep=sep, flush=True)


def until(what, check, seconds=240):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            if value := check():
                say("ok:", what)
                return value
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(1)
    raise SystemExit(f"NOT WITHIN {seconds} s: {what}")


def output(*command):
    done = subprocess.run(command, capture_output=True, text=True, errors="replace")
    return done.stdout + done.stderr


def running():
    if WINDOWS:
        ask = f"Get-Process | Where-Object Path -like '{APP}*' | ForEach-Object Path"
        return output("powershell", "-NoProfile", "-Command", ask).split("\n")[:-1]
    return output("pgrep", "-u", str(os.getuid()), "-af", f"^{APP}").splitlines()


def load(name):
    return json.loads((DATA / name).read_text("utf-8"))


def events():
    return set(DATA.glob("detections/*/*/*/metadata.json"))


def answer(place, path):
    url = f"http://127.0.0.1:{load(place)['port']}{path}"
    request = urllib.request.Request(url, headers={"Accept": "*/*"})
    with urllib.request.urlopen(request, timeout=10) as reply:
        return reply.read().decode()


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "picture.bmp").write_bytes(PICTURE)
    settings = {
        "language": "nl",
        "cameras": {"barn": {"name": "Stal", "source": str(DATA / "picture.bmp")}},
        "detectors": {
            "detector-1": {
                "name": "Alles",
                "cameras": {"barn": {}},
                "exporters": {"disk": [{}]},
            }
        },
    }
    (DATA / "config.json").write_text(json.dumps(settings), "utf-8")
    (DATA / "app.json").write_text(json.dumps({"monitoring": True}, indent=2), "utf-8")


def goes_on(known):
    """This app opened by itself, with the settings there were, and watches."""
    about = json.loads(until("the app answers", lambda: answer("server.json", "/api/v1/access")))
    assert about["device"] == "local" and "0.0.900" in about["version"], about
    snapshot = json.loads(answer("server.json", "/api/v1/snapshot"))
    assert snapshot["language"] == "nl"
    assert [camera["name"] for camera in snapshot["cameras"]] == ["Stal"]
    assert [detector["name"] for detector in snapshot["detectors"]] == ["Alles"]
    assert load("app.json")["monitoring"] is True
    until("it records", lambda: events() - known)
    listed = json.loads(answer("server.json", "/api/v1/recordings"))["total"]
    assert listed == len(events()), (listed, len(events()))
    say("running now:", *running(), sep="\n  ")


def windows(setup, package):
    subprocess.run([setup, "--silent"], check=True, timeout=300)
    until("2.0 opened", running)
    # Its first start asks whether to open at sign-in, the second does not.
    subprocess.run(["taskkill", "/F", "/T", "/IM", "AI Detector.exe"])
    until("nothing runs", lambda: not running(), 30)
    subprocess.run(["reg", "add", RUN, "/v", "AI Detector", "/d", f'"{PROGRAM}"', "/f"], check=True)
    prepare()
    subprocess.Popen([PROGRAM])
    until("2.0 answers", lambda: "AI Detector" in answer("desktop-instance.json", "/"))
    until("2.0 records", events)

    # What "Update and restart" in its menu does.
    known = events()
    inside = APP / "packages" / package.name
    inside.write_bytes(package.read_bytes())
    subprocess.run([APP / "current/ai-detector-web.exe", "--quit"], check=True)
    until("2.0 closed", lambda: not running(), 90)
    subprocess.run([APP / "Update.exe", "apply", "--package", inside], check=True, timeout=300)
    goes_on(known)
    entry = output("reg", "query", RUN, "/v", "AI Detector")
    say("at sign-in:", entry.strip())
    assert f'"{PROGRAM}" --background' in entry
    assert not (APP / "current/ai-detector-web.exe").exists()

    known = events()
    subprocess.run([PROGRAM, "--quit"], check=True, timeout=120)
    until("it closed", lambda: not running(), 90)
    subprocess.run([APP / "Update.exe", "apply", "--package", inside], check=True, timeout=300)
    goes_on(known)


def ubuntu(old, new):
    def install(package):
        subprocess.run(
            ["sudo", "apt-get", "install", "-y", "--reinstall", f"./{package}"], check=True
        )

    install(old)
    prepare()
    start = ["systemd-run", "--user", "--collect", "--quiet", APP / "AI Detector", "--background"]
    subprocess.run(start, check=True)
    until("2.0 answers", lambda: "AI Detector" in answer("desktop-instance.json", "/"))
    until("2.0 records", events)
    for _ in range(2):
        known = events()
        (DATA / "server.json").unlink(missing_ok=True)
        install(new)
        goes_on(known)


if __name__ == "__main__":
    try:
        (windows if WINDOWS else ubuntu)(*map(Path, sys.argv[1:]))
    finally:
        say("left running:", *running(), sep="\n  ")
        for log in sorted(DATA.glob("logs/*.log")):
            say(f"--- {log.name}\n" + "\n".join(log.read_text("utf-8", errors="replace").splitlines()[-40:]))
