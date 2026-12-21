# Upgrading the detector

What someone replacing an older detector, or reading its files from other software, needs to know or do. Changes that need no action are in the Git history, not here.

## Shared camera views

Readers of `individuals/seen.json` should accept an optional `overlaps` map per camera. Each key is a peer's 12-character camera ID. A true value means the detector has learned a shared area.

If you tested a draft that stored camera addresses in `individuals/floors.json`, stop the detector and remove that file. Addresses may include credentials. Current builds learn the counts again using hashed keys.

## Recordings with local checks

Readers of `metadata.json` should allow an optional `dino` object, with the local check's decision, its `rule` and one entry per judged box in `samples`. Readers of an export ZIP should allow an optional `dino-evaluation.json` at its root. The folders on disk and in the ZIP are unchanged. See [recording exports](../web/README.md#recordings).

## What stays compatible

- `config.json` keeps its top-level `detectors`, `onnx` and `health`, and gains an optional `individuals`. Sources, VLM configurations, model names and exporters accept one value or a list.
- Archives stay readable: `detections/<category>/<stage>/<timestamp>/` with `best.jpg`, `clean.jpg`, an optional `video.mp4` and `metadata.json` with its existing required fields.
- Runtime data lives outside the installed program. An upgrade does not rewrite configuration or recordings.
- Docker, macOS, Windows CUDA and Windows ML builds remain supported. Whether a GPU provider actually runs can only be checked on that hardware.

## Configuration written for an earlier detector

Run `--check-config` against the saved file and correct what it reports. These are deliberate differences from earlier releases:

- Configuration is validated before anything starts and is never repaired or rewritten. Unknown options are errors; remove `yolo.strategy`, which never had an effect.
- Nothing creates a configuration implicitly. A missing file is an error; `--init-config` writes a template and refuses to overwrite.
- `frames_min` defaults to `3` on every platform. Set `6` explicitly to keep the old CUDA default. It counts matching observations in an event; they need not be consecutive. Delivery also requires that many observations with a class outside cooldown. Observations containing only classes still in cooldown cannot qualify a new alert, and another class's alert does not restart their cooldown.
- Verification is switched by `key` alone. A null or omitted key turns an entry off and no longer falls back to credentials from the environment; `""` selects an unauthenticated local service. Add the key to every verifier that should keep running.
- A verifier must answer exactly `{"detected": true}` or `{"detected": false}`. Custom providers and fixtures that return `confidence` or `reasoning` are rejected.
- Failed verification is its own outcome. It does not send ordinary Telegram or webhook notifications; disk may keep the event under `unvalidated` with `validation_error`.
- Disk `directory` is one category name under `detections/`, such as `mounts`. Move an old absolute output root to `--data-dir` and choose a category name.
- Put finite files and live streams in separate detector definitions. Unsupported URL schemes, missing hosts, out-of-range ports and HTTP image URLs fail the check instead of reconnecting forever.
- Relative media and model paths resolve against the configuration's folder. Output goes there or to `--data-dir`; downloaded models go to its `models/` folder.
- Python 3.12 or newer is required. [`.python-version`](.python-version) pins the version used for development, CI and native builds.
- The generated schema names follow the Python classes: tools that refer to `$defs` directly use `SourceConfig` and `TelegramConfig`.
- Custom `config.json` files with hand-written `individuals.providers.departure` must include `repeat_max` (seconds; bundled Cow presets set `60` and raise `early_max` to `20`). Installations following a bundled identity preset update automatically.
- Custom `config.json` files with `individuals.providers.readers` name two models instead of three: `finder` is a text detector of Ultralytics as a `.pt` file or link and `reader` a recognition model of PP-OCR as ONNX. `lines`, `characters`, `lines_confidence`, `margin` and `line_margin` are gone, `size` and `reach` are new and required, and `height_min` is the height of a word's characters instead of a tag's. The [detector's guide](README.md#individuals) lists them with the values tried.

## Files other software reads

- Each delivered event has an `event_id` in `metadata.json`; metadata written before that has none and stays valid.
- Disk `strategy: "ALL"` now writes non-best event frames at JPEG quality 85 (instead of re-encoding raw arrays at quality 95); `best.jpg` and `clean.jpg` are still encoded from the raw best frame.
- A person's review is the optional `review` object in `metadata.json` (`validated`, `source`, `reviewed_at`), written by the web application. `validated` stays the validator's own result.
- `metadata.json` may carry `individuals` (track, label, sighting, `name` when recognised, and candidates with scores) and `individuals_error`. Both are null when individuals are not recognised; archives without them stay valid.
- With `individuals` configured, the data folder gains `individuals/`: sightings the detector writes once and keeps while named, held live (for a 30-minute monotonic grace window), or referenced by a saved recording (and removes immediately when listed under `discarded`), `provided.json` of the names an identity provider gave (follow-up sightings saved from a confirmed-guess track also carry `"confirmed": true`, omitted when false; downgrading to an earlier detector build requires removing any `"confirmed"` keys from `provided.json`), `places.json` of how many individuals each of its places let out and named, `seen.json` of recognised individuals per 12-character camera ID, last-seen location per name and optional `suspects` awaiting review, which the detector replaces too, `passages.jsonl` (and rotated `passages.jsonl.1`) recording causal pre-label recognition metrics per external naming, and `names.json`, which people write. `event_id` in `sighting.json` is null for a track saved before its event.
- Live preview boxes gain `identity`, null unless individuals are configured and the track is saved, and `outline`, empty unless a segmentation model outlined a tracked individual. Write `names.json` by replacing the whole file, so the detector never reads it half written. See [individuals](ARCHITECTURE.md#individuals).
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

1. Keep the current executable or container available, and copy `config.json`.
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
