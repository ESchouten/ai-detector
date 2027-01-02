# Upgrading the detector

What someone who updates, or reads the detector's files from other software, needs to know or do. The application upgrades by itself; changes that need no action are in the Git history, not here. Coming from version 2.0, only the first part is new.

## The web app of versions 1.0 and 2.0

The web app is replaced by an app for the computer, the browser and phones, with its server in the detector, `aidetector --serve`. An installed application updates to it as to any other version, keeps its settings, recordings and connected phones, and goes on watching. What needs doing:

- **Ubuntu**: the app is found at port 8070 instead of 80, so `http://<computer>:8070`. A bookmark or a phone's home-screen link to the old address needs the new one. Why is in the [distribution guide](../distribution/README.md#port-80-on-linux).
- **A Mac with "Open at login" on**: the Mac goes on opening the app, with its window. To have it beside the clock only, take AI Detector out of the list under **System Settings → General → Login Items**, and turn on **Open when you sign in** in the app, under **Settings → Updates and starting up**.
- **A computer where the web app was at port 8080 to 8089**, because another program had port 80: the app moves to 80 if that is free now, else to 8070 to 8079. Bookmarks need the new address, which **Settings → Phones and computers** shows.
- **Docker**: the image holds no Node any more. `PORT` is read as before. A Compose file that runs its own `command` or `entrypoint` runs `/app/server` instead of `node /app/node-server.mjs`.
- **From source**: the server's packages are the extra `server`, so `uv sync --extra default --extra server`; a detector that runs without the server needs only an inference extra.

The files `desktop-instance.json` and `desktop-shutdown.json` in the data folder are no longer used and can be deleted.

## Settings of version 1.0

`config.json` now holds everything a person sets, with cameras, recipients and AI connections each told once and used by their ID; the [configuration guide](../config/README.md#how-configjson-is-laid-out) shows how. The application converts the settings of version 1.0 when it first starts. To go back to that version, put the copies ending in `.version-1.0` back. Recordings stay, but it does not show the ones made since.

A detector that runs without the application refuses the old form. Start from what `--init-config` writes, or convert the file:

| Version 1.0 | Now |
| --- | --- |
| `"detectors": [{ … }]` | `"detectors": { "mounting": { … } }`, each under an ID of your choice |
| `detection.source` | An entry of `cameras` with that `source`, whose ID the detector lists under `cameras` |
| `detection.areas.<source>` | `area` with that camera, in the detector's `cameras` |
| `exporters.telegram` with `token`, `chat`, `quiet` | An entry of `recipients`, named in `exporters.telegram[].recipient` |
| `vlm` with `model`, `key`, `url`, `headers` | An entry of `ai_connections`, named in `vlm[].connection`; an entry whose `key` was null gets none and is not asked |
| An Ollama `url` without `/v1`, a model that begins with `ollama_chat/` | The `url` with `/v1` at its end, `ollama/` |
| A webhook to ntfy made by **Connect ntfy** | `alarm.topic`, and `exporters.alarm: true` |

So this file of version 1.0:

```json
{
  "detectors": [
    {
      "detection": { "source": "rtsp://192.168.1.20/stream", "interval": 1 },
      "yolo": { "model": "yolo11n.pt" },
      "exporters": { "disk": {}, "telegram": { "token": "123:abc", "chat": "456" } }
    }
  ]
}
```

becomes:

```json
{
  "cameras": { "de5191ff1518": { "source": "rtsp://192.168.1.20/stream" } },
  "recipients": { "farmer": { "token": "123:abc", "chat": "456" } },
  "detectors": {
    "people": {
      "cameras": { "de5191ff1518": {} },
      "detection": { "interval": 1 },
      "yolo": { "model": "yolo11n.pt" },
      "exporters": { "disk": {}, "telegram": { "recipient": "farmer" } }
    }
  }
}
```

A camera's ID is what its recordings are kept under. Those of version 1.0 carry the first 12 characters of the SHA-256 of its address, as in `metadata.json`: use them as the ID to keep the recordings with the camera.

## Calving Catcher and the raised tail

Calving Catcher now looks for a raised tail too, once **Raised tail** is switched on in the detector's settings, so the separate preset for it is gone. A detector made from that preset goes on with the settings it has, but gets no newer model. To replace it, add a second Calving Catcher with only **Raised tail** on. In one detector with the signs of a birth, a raised tail rings the same phone alarm.

## AI services

An AI model is asked directly instead of through LiteLLM. Google's Gemini and every service that takes chat completions as OpenAI does go on working; the [detector guide](README.md#verification) names them. One that LiteLLM translated for, such as `anthropic/`, `azure/`, `bedrock/` or `vertex_ai/`, does not: use its model through OpenRouter, or give the `url` at which the service takes chat completions.

## NVIDIA cards on Windows

The NVIDIA driver has to be of branch 580 or newer. With an older one detection runs on Windows ML, and the app asks to update the driver.

## Files and messages other software reads

- Recordings stay where they were, `detections/<category>/<stage>/<timestamp>/`, with the same files. `metadata.json` also names the `detector` and, when individuals are followed, the `individuals`.
- A webhook carries everything that `metadata.json` says. The fields it had in version 1.0 are still there under the same names; `crop` is the picture, as before.
- `--managed` takes the place of `--control-stdin`, `--status-json` and `--live-preview`: the detector and the program that started it exchange [messages](ARCHITECTURE.md#the-connection-with-the-server) over its output and input. The folder `live/` is no longer used and can be deleted.

## Identities of test versions

Identities were only in test versions. Their names and pictures stay, in the folder of their kind, `individuals/cow/`. Their settings do not: turn on **Recognise cows** in the settings again, and connect Agrigate there under **Identity providers**, which has to be version 2.0 or newer. The exits of its places are found again, or are tapped in the picture.
