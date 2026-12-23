# Upgrading the detector

What someone replacing an older detector, or reading its files from other software, needs to know or do. Changes that need no action are in the Git history, not here.

## Settings of version 1.0

`config.json` now holds everything a person sets, with cameras, recipients and AI connections each told once and used by their ID; the [configuration guide](../config/README.md#how-configjson-is-laid-out) shows how. The application converts the settings of version 1.0 when it starts. Nothing needs to be done, but going back to an earlier version means putting the copies ending in `.version-1.0` back.

A detector that runs without the application refuses the old form. Start from what `--init-config` writes, or convert the file:

| Version 1.0 | Now |
| --- | --- |
| `"detectors": [{ … }]` | `"detectors": { "mounting": { … } }`, each under an ID of your choice |
| `detection.source` | An entry of `cameras` with that `source`, whose ID the detector lists under `cameras` |
| `detection.areas.<source>` | `area` with that camera, in the detector's `cameras` |
| `exporters.telegram` with `token`, `chat`, `quiet` | An entry of `recipients`, named in `exporters.telegram[].recipient` |
| `vlm` with `model`, `key`, `url`, `headers` | An entry of `ai_connections`, named in `vlm[].connection`; an entry whose `key` was null gets none and is not asked |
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

## Recordings with local checks

Readers of `metadata.json` should allow an optional `dino` object, with the local check's decision, its `rule` and one entry per judged box in `samples`. Readers of an export ZIP should allow an optional `dino-evaluation.json` at its root. The folders on disk and in the ZIP are unchanged. See [recording exports](../web/README.md#recordings).

## What stays compatible

- Settings of version 1.0 are [converted](#settings-of-version-10) by the application. Questions, model names and exporters accept one value or a list.
- Archives stay readable: `detections/<category>/<stage>/<timestamp>/` with `best.jpg`, `clean.jpg`, an optional `video.mp4` and `metadata.json` with its existing required fields.
- Runtime data lives outside the installed program. An upgrade does not rewrite recordings, and keeps the settings it converts.
- Docker, macOS, Windows CUDA and Windows ML builds remain supported. Whether a GPU provider actually runs can only be checked on that hardware.

## Configuration written for an earlier detector

Run `--check-config` against the saved file and correct what it reports. These are deliberate differences from earlier releases:

- The detector validates its configuration before anything starts and never repairs or rewrites it. Unknown options are errors; remove `yolo.strategy`, which never had an effect.
- Nothing creates a configuration implicitly. A missing file is an error; `--init-config` writes a template and refuses to overwrite.
- `frames_min` defaults to `3` on every platform. Set `6` explicitly to keep the old CUDA default. It counts matching observations in an event; they need not be consecutive. Delivery also requires that many observations with a class outside cooldown. Observations containing only classes still in cooldown cannot qualify a new alert, and another class's alert does not restart their cooldown.
- Verification is switched by `connection` alone. A question without one is not asked, and nothing falls back to credentials from the environment. A connection without a `key` is an unauthenticated local service.
- A verifier must answer exactly `{"detected": true}` or `{"detected": false}`. Custom providers and fixtures that return `confidence` or `reasoning` are rejected.
- Failed verification is its own outcome. It does not send ordinary Telegram or webhook notifications; disk may keep the event under `unvalidated` with `validation_error`.
- Disk `directory` is one category name under `detections/`, such as `mounts`. Move an old absolute output root to `--data-dir` and choose a category name.
- Put finite files and live streams in separate detector definitions. Unsupported URL schemes, missing hosts, out-of-range ports and HTTP image URLs fail the check instead of reconnecting forever.
- Relative media and model paths resolve against the configuration's folder. Output goes there or to `--data-dir`; downloaded models go to its `models/` folder.
- Python 3.12 or newer is required. [`.python-version`](.python-version) pins the version used for development, CI and native builds.

## Files other software reads

- Each delivered event has an `event_id` in `metadata.json`; metadata written before that has none and stays valid.
- Disk `strategy: "ALL"` now writes non-best event frames at JPEG quality 85 (instead of re-encoding raw arrays at quality 95); `best.jpg` and `clean.jpg` are still encoded from the raw best frame.
- A person's review is the optional `review` object in `metadata.json` (`validated`, `source`, `reviewed_at`), written by the web application. `validated` stays the validator's own result.
- `metadata.json` may carry `individuals` (track, label, sighting, `name` when recognised, and candidates with scores) and `individuals_error`. Both are null when individuals are not recognised; archives without them stay valid.
- With `individuals` configured, the data folder gains `individuals/`: the sightings a person can name, and small JSON files. The detector writes all of them but `names.json`, which holds what people said and is the only one another program should write, whole. [`contract/individuals.py`](src/aidetector/contract/individuals.py) lists them.
- Live preview boxes gain `identity`, null unless individuals are configured and the track is saved, and `outline`, empty unless a segmentation model outlined a tracked individual. See [individuals](ARCHITECTURE.md#individuals).
- Status records for the launcher (`--status-json`) and live pictures (`--live-preview`) are versioned protocols between the detector and the web application of the same release. Deploy both from one release.

## Windows ML

Automatic provider selection no longer uses experimental WebGPU. Set `onnx.provider: "WebGpuExecutionProvider"` to keep using it.

## Docker

There is one image now, `ghcr.io/eschouten/ai-detector`: the web application starts and supervises the detector inside it, so detector settings apply without restarting a container. The separate `ai-detector-web` image is no longer published, and the `ai-detector` image no longer runs the detector as its default command.

To move an installation that used the two images:

1. Stop it with `docker compose down`, and back up the data folder.
2. Replace the Compose file with [`example/compose.yml`](../example/compose.yml), which also serves a Jetson with JetPack 7.2. It has one service and uses the host's network on port 80.
3. Give the data folder to the image's user: `sudo chown -R 999:999 .` in that folder. The web image wrote its files as another user, which the single image cannot change.
4. Start it with `docker compose up -d --force-recreate`. A container that keeps restarting with `can't open file '/app/src/aidetector/__init__.py'` still runs the old image's command, which a tool such as Portainer or Synology Container Manager kept when it replaced only the image: recreate it this way, or delete it and create it again in that tool.

Running the detector alone still works by naming the command: `python3 -m aidetector`.

## Jetson

JetPack 6 is not supported, and the published `-jetpack6` images receive no updates. Do not point a JetPack 6 host at the generic `latest` image.

JetPack 7.2 runs the standard ARM64 CUDA 13 software on Orin and Thor, so the ARM64 image is built from plain Ubuntu 24.04 with the standard PyTorch build for CUDA 13, as Ultralytics' [Jetson guide](https://docs.ultralytics.com/guides/nvidia-jetson/) describes for a native installation; use it with [`example/compose.yml`](../example/compose.yml), which replaces the earlier `compose.jetson.yml` and is the same service. It starts on PyTorch on the GPU and prepares TensorRT 10 engines in the background, taking them at the next start; without a GPU it says so in the log and detects on the processor.

GPU inference and TensorRT are checked on a Jetson Orin Nano with JetPack 7.2 and one RTSP camera: detection runs on the GPU with PyTorch, the engine for a YOLO26m model takes about twenty minutes to build with TensorRT 10.16 from NVIDIA's Jetson packages, and from the next start of monitoring TensorRT takes about 16 ms per frame where PyTorch takes 45 ms. A Thor is untested. Before moving a farm installation, check it on that board with the farm's own cameras, and back up the mounted settings and recordings.

## Upgrade steps

1. Keep the current executable or container available, and copy `config.json` and `app.json`.
2. Check the saved configuration with the replacement. Correct only what it reports.
3. Run a recording into a separate data folder and compare how events are grouped and delivered.
4. Stop the old detector before starting the replacement on the same output folder. Never run two versions against one live folder.
5. To go back: stop the replacement, restore the previous program and configuration, and start it again. Archives need no conversion in either direction.

From `detector/`:

```sh
uv sync --locked --extra default
uv run --no-sync aidetector --config /path/to/saved-config.json --check-config
uv run --no-sync aidetector --config /path/to/recorded-input-config.json --data-dir /path/to/trial-output
```

For an executable, replace `uv run --no-sync aidetector` with its path. In Docker, configuration and output stay under the mounted `/data`. For the trial, use a copy of the configuration that points to a local recording and model and a disk exporter; leave verifiers and notification destinations in only when their requests are intended.

A finite run exits with `1` after any verification or delivery failure and `2` for a configuration error. Look for `validation_error` in `unvalidated/*/metadata.json` when checking that a provider is reachable.

## What the tests cannot tell you

Tests and package checks use local stand-ins for cameras, providers and notification services. They do not establish model quality, provider accuracy, or that Windows ML, NVIDIA or Jetson hardware runs the model. Check those on the target system.
