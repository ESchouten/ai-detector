# AI Detector: the detector

The Python detector reads cameras or recorded media, groups YOLO observations into events, can compare them with local reviews or verify them with a vision language model, and delivers them to disk, Telegram or HTTP endpoints.

Most people use it through the [complete application](../README.md). This guide is for running it by itself and for working on it. Coming from version 1.0, read [MIGRATION.md](MIGRATION.md).

## Run it

Use [uv](https://docs.astral.sh/uv/), which selects the Python version pinned in [`.python-version`](.python-version). All commands run from `detector/`.

```sh
uv sync --locked --no-dev --extra default
uv run --no-sync aidetector --init-config   # writes config.json; edit it
uv run --no-sync aidetector --check-config
uv run --no-sync aidetector
```

Install exactly one runtime extra per environment. They share the `onnxruntime` import name, so never combine them or use `--all-extras`.

| Extra | Runtime |
| --- | --- |
| `default` | Core ML on macOS for `.pt` models; CPU Torch on Linux; standard ONNX Runtime |
| `nvidia` | PyTorch with CUDA 13 and ONNX Runtime GPU; needs NVIDIA driver branch 580 or newer |
| `windowsml` | Windows ML runtime and Windows App SDK bindings |

| Flag | Effect |
| --- | --- |
| `--init-config` | Writes a template; refuses to overwrite a file. A normal run never creates or repairs configuration. |
| `--check-config` | Validates fields, bounds and source syntax without loading models, opening sources or making requests. |
| `--config FILE --data-dir FOLDER` | Keeps runtime data apart from the program. Relative input and model paths resolve against the configuration's folder; the data folder defaults to it and holds `detections/`, `models/` and `logs/`. |
| `--test-vlm FILE` | Checks a verifier connection with generated media, without starting detection. |
| `--managed` | Exchanges [messages](ARCHITECTURE.md#the-connection-with-the-application) with the program that starts it: status and live pictures on the output, commands on the input, whose end stops it. |
| `--log-level` | `WARNING` hides routine activity; `DEBUG` adds per-batch details. |

**Executables and Docker.** [Releases](https://github.com/ESchouten/ai-detector/releases) carry the application installers, and the detector inside them takes the same flags; `--version` reports the build and runtime type. The [container image](../README.md#docker) holds the detector together with the web application that starts it; `docker run --rm IMAGE python3 -m aidetector …` runs the detector by itself from `/data`. A package that passes its smoke test has not shown that every GPU provider works on every machine.

**Jetson.** The ARM64 image is for Orin and Thor with JetPack 7.2; JetPack 6 is not supported. It prepares TensorRT engines before monitoring starts, because building one beside a running detector takes more memory than an Orin has. On an Orin Nano with one RTSP camera, the engine of a YOLO26m model took about twenty minutes to build, and then about 16 ms per frame where PyTorch takes 45 ms. A Thor is untested.

**Stopping and exit codes.** Ctrl+C or SIGTERM stops acquisition, flushes eligible events and drains accepted deliveries. Exit `0` is success or a graceful stop, `1` an application, verification or delivery failure, and `2` a configuration error. The detector does not restart itself.

**Logs.** Console and `logs/detector.log` in the data folder, rotating at 2 MiB with five backups. Lines name detectors and cameras by their ID, never by address. Credentials are masked, also in tracebacks; images, prompts and request bodies are never logged.

## Configuration

A minimal configuration that archives detections from a local file:

```json
{
  "cameras": {
    "entrance": {"source": "video.mp4"}
  },
  "detectors": {
    "people": {
      "cameras": {"entrance": {}},
      "yolo": {"model": "yolo11n.pt", "confidence": 0.5, "frames_min": 3},
      "exporters": {"disk": {}}
    }
  }
}
```

All options are in [`config.schema.json`](../config/config.schema.json), and the [configuration guide](../config/README.md#how-configjson-is-laid-out) shows how the parts refer to each other. Questions, model names and exporters accept one value or a list. Unknown fields and IDs, a detector without cameras, two cameras with one address, negative durations and invalid confidence ranges fail validation.

### Input

| Setting | Default | Meaning |
| --- | --- | --- |
| `cameras.<id>.source` | required | Local image or video, HTTP video, RTSP/HTTP stream, or a camera index as a string such as `"0"` |
| `detectors.<id>.cameras` | required | The cameras a detector watches, by ID. `area` limits one to a part of its picture, by its corners as fractions of the width and height: a detection counts only when the middle of its box is inside |
| `detectors.<id>.kind` | none | The kind of [individual](#individuals) a detector is about, such as `cow`: its recordings and webhooks say so |
| `detectors.<id>.facts` | `[]` | What a message on Telegram tells of an individual, and of each that a doubtful one resembles, in this order, such as `inseminated`: IDs of the system that the application is connected to. What that system does not know is left out |
| `detectors.<id>.classes_off` | `[]` | Classes of its model that a detector does not look for, whatever `yolo` says of them. At least one has to be left |
| `detection.interval` | `0` | Minimum seconds between sampled frames; files use media time and are not paced |
| `detection.frame_retention` | `15` | Frames kept per live source for each evaluation: the latest is evaluated, earlier ones give context. With an interval, or when an evaluation takes long, frames in between are kept evenly spread, so event videos stay smooth |
| `detection.frames_width` | `1280` | Maximum input width; aspect ratio is kept and smaller frames are not upscaled |

- Detectors that watch the **same live camera** share its connection and its decoded frames. Each keeps its own sampling, frame size, tracking and event rules.
- Use separate detectors for files and live streams. Files in one detector are processed in order, and each file's end closes its own event. Live captures reconnect after expected failures.

### Detection and events

| `yolo` setting | Default | Meaning |
| --- | --- | --- |
| `model` | required | Local `.pt`, `.onnx` or `.engine` file (an engine only where TensorRT is installed: on a Jetson, or on Windows with a recent NVIDIA card), stock Ultralytics weight name, or HTTP(S) model URL |
| `task` | `"detect"` | `"detect"` or `"segment"`; must match the model |
| `confidence` | `0` | Minimum score, or a class map such as `{"person": 0.8}`; a map selects only those classes |
| `imgsz` | `640` | Inference input size |
| `frames_min` | `3` | Matching observations an event needs; they need not be consecutive |
| `frames_interval` | `0` | Seconds between the pictures an event is made of, whatever the detector's own interval, for what goes on for long; `0` takes all |
| `time_max` | `60` | Event duration limit, from the first matching observation |
| `timeout` | `5` | Inactivity limit since the last match; `0` disables it |
| `include_trailing_time` | `1` | Maximum trailing context after the last match |
| `cooldown` | `0` | Per-camera cooldown after acceptance, in seconds or a class map |
| `individual_cooldown` | none | For how many `seconds` (a day by default) nobody is alerted again of a step of an individual whose name is known. `steps` are lists of classes that say the same; see [individuals](#individuals) |
| `contains` | none | What another model must find inside a box for it to count; see [below](#what-a-box-must-hold) |
| `tracking` | `false` | `true` follows every class with the Ultralytics Tracker. A class map follows only the classes set to `true`; see below |

`tracking` is one value for every class or a value per class, like `confidence`. With `true`, every class is followed and an object counts from the second or third picture it is in. With a map such as `{"cow": true, "mounting": false}`, the classes set to `true` are followed for the live view and identities and start no events. The other classes, set to `false` or left out, start events without being followed.

For a single segmentation model with both individuals and events, set `"task": "segment"` and `"tracking": {"cow": true}` under `yolo`. Include `cow` and the desired event classes in the confidence map, for example `"confidence": {"cow": 0.3, "mounting": 0.6, "waterbag": 0.5}`. These are example thresholds. Add `cow` to `individuals.labels` for identification.

A cow remains visible in the live view without causing an alert. A mounting box can identify the animals it contains, and a small sign such as a waterbag the only animal whose box it lies in.

- Standard names such as `yolo11n.pt` are downloaded by Ultralytics; model URLs are downloaded once into the cache. Prepared ONNX models, TensorRT engines and Windows ML compiled models are cached under `models/prepared/`, which can be deleted while detection is stopped. See [inference backends](ARCHITECTURE.md#inference-backends).
- An event needs `frames_min` observations containing a class outside its cooldown. Each observation counts once; context and observations containing only classes still in cooldown do not count. Approved and deliberately unvalidated events start cooldown for the classes outside cooldown, using each class's best qualifying observation. A class still in cooldown keeps its previous timer; rejected and failed events do not start cooldown.
- Without `yolo`, each sampled frame goes straight to the verifier and the exporters, and disk files it under `unclassified` unless `directory` is set.

### What a box must hold

One model can check another. A mounting takes two cows, but a model that looks for mountings sometimes sees one in a single cow that lies down. With `yolo.contains`, a box counts only when a second model finds enough inside it:

```json
"contains": { "model": "cows.pt", "confidence": { "cow": 0.3 }, "count_min": 2, "share_min": 0.15 }
```

This asks for at least two cows that each fill 15% of the box or more. The second model is a segmentation model, and what fills the box is measured by the outlines that it finds in the whole picture. Two outlines that lie half or more in each other are one cow that was found twice. A box that holds too little is gone before an event is made of it: it is not drawn, not recorded and starts nothing. The classes that a `tracking` map follows are left alone.

The second model looks only at pictures in which the first found something, so it costs little on a quiet camera. It lets `confidence` be lower than the first model could be trusted with by itself. An animal that is hidden behind another is not counted, and then a real one is missed.

### Local DINOv2 checks

A preset, or a detector in `config.json`, can add a local check with an image model under `dino`. No bundled preset has one yet: it waits for a trained model that was measured on farm footage. YOLO detections form an event before any verification runs. The check then looks at the strongest picture of every class in the event and at its first and last picture with a box, and judges every box in them. A local rejection skips the VLM and ordinary alerts. Disk keeps the recording by default.

**A model trained with the detector.** A model trained on the same footage as the YOLO model judges each box by itself, from the first event on. A box counts as real when any class the detector raises alerts for reaches its `confidence` (0.5 by default, or a value per class; a class left out of such a map is not judged). So one sign of a calving taken for another still counts. The event is stopped only when every box in at least three pictures was judged and none counts as real. A box of a class the model does not name is never held against the event.

Such a model is one ONNX file:

| Part | Contract |
| --- | --- |
| Input | Float32 RGB pictures as N×3×H×W. With an open height and width, pictures are squares of `size`. |
| Output `scores` | N×C, one probability from 0 to 1 per name, not logits. Sigmoid is preferred: softmax divides a real event over classes that look alike. |
| Output `embedding` | N×D, or N×T×D with the picture's embedding first. |
| Metadata `names` | A JSON list of the C class names, spelled as the YOLO model's. Other names, such as `background`, are allowed and never make an event real. |
| Metadata `margin` | The share of a box's width and height added on each side of the pictures it was trained with, clipped to the frame. 0.35 without it. |
| Metadata `mean`, `std`, `letterbox` | As for [models that recognise individuals](ARCHITECTURE.md#individuals): ImageNet's normalisation and a stretched picture without them. |

Train it on what the detector will show it: the labelled boxes of the YOLO training set as examples of their class, and the boxes the trained YOLO model finds that match no label as examples of nothing, all cut out with the same margin. A model that breaks the contract is refused at startup with a warning, and detection continues without the check.

**The camera's own reviews.** Any model's embeddings also compare a box with previous manual reviews from the same camera in the same recordings folder, whatever class they had. That needs at least three confirmed events and three false alarms (`examples_min`), and pictures with a single box. When every sampled picture favours one side by more than `margin_min` (0.05) and reaches `similarity_min` (0.85), the reviews decide, before the model: a farm can correct the model in both directions. These are initial cosine similarity thresholds with no probability calibration. Corrections and undo affect subsequent comparisons. A model without `names`, such as plain DINOv2 Small, only compares with reviews.

`"mode": "observe"` (the default if omitted) records what the check would do without stopping anything, and `"filter"` stops events. During evaluation, check [recording exports](../web/README.md#recordings) for both suppressed false alarms and real events that were missed. The filter can make mistakes.

In `metadata.json`, `dino.source` says whether the `model` or the camera's `reviews` decided, and `dino.rule` identifies the model and the settings used for that event. Each item in `dino.samples` is one box: its time in seconds from the start of the event, its class, the model's `scores` and the similarities to confirmed events and false alarms. Inspect individual samples to see why an event was stopped.

### Verification

`vlm` takes one question or an ordered list. Only those with a `connection` are asked. The local check follows its preset independently.

| Field | Default | Meaning |
| --- | --- | --- |
| `prompt` | required | The question |
| `classes` | `[]` | Asks it only about an event with one of these classes, instead of the questions that name none |
| `connection` | `null` | Whom to ask: the ID of one of `ai_connections` |
| `strategy` | `"VIDEO"` | `"VIDEO"` sends the event clip, `"IMAGE"` the best cropped frame |
| `crop_padding` | `0.1` | Extra crop margin |
| `timeout`, `attempts` | `30`, `3` | Request timeout in seconds, and attempts per model for transient failures |

An entry of `ai_connections` has a `model`, or an ordered list of them, the service's `key`, left out for one that asks for none, and optionally its `url` and extra request `headers`. Keys in the environment are never used.

A model's name begins with its service: `gemini/`, or one that takes chat completions as OpenAI does: `openai/`, `openrouter/`, `mistral/`, `groq/`, `xai/`, `ollama/`, `lm_studio/` or `hosted_vllm/`. Any other service that does needs a `url`, up to and without `/chat/completions`. Only Gemini, OpenRouter and vLLM are known to take a video; ask the others with `strategy` `"IMAGE"`.

The answer must be exactly one Boolean field, `detected`; a valid negative answer is final. Google's `gemini/gemini-decision-…` models give a probability instead, and at least 0.5 is a yes. Transient failures retry, invalid answers and permanent errors move to the next model, and a media encoding failure moves to the next entry. Media sent for verification has no overlays.

The outcomes are **approved**, **rejected**, **unvalidated** (no final verdict) and **failed** (no verifier could answer). A failed verification sends no notification; disk can keep it under `unvalidated` with `validation_error`.

### Delivery

Every exporter accepts `confidence`, `crop_padding` (`0.1`) and `export_rejected`, which defaults to true for disk and false for Telegram and webhooks. Destinations are attempted independently, without hidden retries.

**Disk.** `directory` is one category name under `detections/` (default: the best class); `strategy` is `"BEST"` or `"ALL"`, which also writes every event frame (non-best frames are stored as quality-85 JPEGs while the window is open). An archive is `best.jpg`, `clean.jpg`, `video.mp4` and `metadata.json` under `detections/<category>/<approved|rejected|unvalidated>/<timestamp>/`. Files are published together and an existing event is never overwritten. `metadata.json` names the camera by its ID, never by its address. The web application adds a person's `review` to `metadata.json`; the detector never writes it.

**Telegram.** Needs a `recipient`, the ID of one of `recipients`, which has the bot's `token` and the `chat`, and may have `quiet` hours: a `start` and `end` such as `"22:00"` and `"06:00"`, in the computer's local time, between which alerts arrive without sound. `alert_every` (`1`) plays the sound on every Nth alert. Photos are limited to 10 MB and videos to 12 MB. Alerts carry 👍 and 👎 buttons tied to the event's `event_id`; the web application receives the reviews.

**Phone alarm.** `"alarm": true` rings the phones that listen to the ntfy topic in `alarm.topic`, with a picture of the event.

**Webhook.** Needs `url`; defaults to `method: "POST"` and `data_type: "binary"` (form fields and files), with `base64` (JSON), `none` and `file` (the first chosen picture or video as the whole body, or `body` without one) as alternatives. `headers` adds headers, `token` becomes the `Authorization` value, `body` replaces the generated content, and `data_max` limits each attachment. The payload is what `metadata.json` of a recording says: among others `event_id`, `detector`, `kind`, `camera`, `confidence`, `timestamp`, `start`, `duration`, `validated` and the `individuals` with their `kind` and `name`; [contract.schema.json](../config/contract.schema.json) describes it. In a form, lists and objects are JSON.

| Field | Telegram | Webhook |
| --- | --- | --- |
| `include_image` (clean full frame) | `false` | `false` |
| `include_plot` (annotated full frame) | `false` | `false` |
| `include_crop` (annotated crop) | `false` | `true` |
| `include_video` | `true` | `false` |
| `video_width`, `video_crf` | `1280`, `28` | `1280`, `28` |
| `timeout` | `30` | `30` |

### Individuals

`individuals` says who each tracked individual is, on every camera of a detector that has `yolo.tracking` on and a segmentation model (`"task": "segment"`); of several such detectors on one camera the first counts. It holds one part per kind of individual, under an ID such as `cow`: each kind has its own models, names and folder, and a name belongs to its kind. Nobody is followed without it. An [identity preset](../config/README.md#identity-presets) fills it in: [cow.json](../config/identity/cow.json) states every number, and the [schema](../config/config.schema.json) says what each means.

| Field | Default | Meaning |
| --- | --- | --- |
| `labels` | required | Detection classes whose tracked objects are individuals. An object of any of them has the first one, so the classes that a model takes such an individual for by mistake can follow it |
| `model` | none | ONNX embedding model that recognises them, as a path or link; see [its contract](src/aidetector/adapters/embedding.py). Without one an individual only has the name someone gives it |
| `precision` | `0.99` | Share of recognised names that must be right when the installation sets its threshold |
| `pictures` | required | Which pictures are kept of an individual that came by a name, the model that says how alike two are, and when a new track goes on where another was lost |
| `floor` | none | How the floor that two cameras share is found, so that a name goes along from one to the other |
| `places` | none | When an individual has come out of a place, and how the point where it does is found; required for places |
| `readers` | none | Readers of the name an individual carries on itself, such as the number on its ear tag, each under a name of its own |

What depends on the installation stands beside it: a camera's `exits` says where individuals come out of each place in its picture, such as a milking robot, and its `readers` which readers read it. Who is at a place comes from the application, which asks the systems in `providers`: `providers.agrigate` has the address and token of [Agrigate](https://github.com/ESchouten/agrigate) 2.0 or newer, whose clock has to agree with this computer's. A detector run by itself gets no names from places.

- A track is saved as a sighting a few seconds after it appears, under `individuals/<kind>/sightings/` in the data folder. People name sightings in the web application, on the live picture, a recording or the Identities page. Sightings without a name go half an hour after their individual was last seen, unless a recording shows them.
- An individual that comes by a name, from a person, a place or a reader, is followed for two minutes, and the pictures that differ from those already kept under the name are kept. A person's name stands above the others.
- Recognition starts by itself once two individuals are named on two days, or at three different hours of the first day, the least from which the installation can check its own threshold. Until then, and for an individual it is not sure of, it only suggests names.
- Alerts show `412` for a known individual and `412 / 233?` for suggestions, or `Cow 412` when the application has words for its kind. On Telegram a known one is followed by the `facts` of the detector, such as `Cow 412 · Inseminated 21 days ago`, and below suggestions stands a line with those of each, such as `233 · Dry · 258 days pregnant`. `metadata.json` lists them under `individuals`, or the reason there are none under `individuals_error`. They are those who were inside the event's boxes, and the one that a small box is on, such as the legs of a calf on the cow. So a detector that follows nobody itself, such as one that finds a mounting, names them too when another detector follows them on the same camera.
- With `yolo.individual_cooldown`, Telegram, the phone alarm and webhooks each hear of every step of a known individual once in that time, on whatever camera. Calving Catcher has three steps, each once a day: a raised tail, the calving (`waterbag`, `legs`, `head`, `body`) and the calf. Recordings go on. Whatever is not surely known to be told already alerts as it does without: a sign of an individual without a name or with only a suggestion, a sign that lies on two of them or on nobody, such as a calf that walked away from its mother, and an alert that could not be delivered. A restart forgets what was told, so it is told once more. Two that the model takes for one individual share its silence.
- A place's exit is a point, `"exits": {"agrigate": {"Robot 1": [0.45, 0.4]}}` as fractions of the picture's width and height, or `"auto"` to find it from where individuals are first seen when the place lets one out. At a place they walk through, such as a selection gate, it is where they come into the picture, and the camera must first see each one after the gate identified it. A camera that sees them before that gives them the name of the one in front, or none. Only the places listed for a camera are watched there.
- A reader needs individuals close by: a tag about 40 pixels high, its digits about 11. It reads the camera's own picture, not the one shrunk to `detection.frames_width`. `pattern` says what a name looks like; with a system connected that knows them all, such as Agrigate, a read only counts when one of them carries it, such as a cow her work number or the end of her life number. The Cow presets have a reader of ear tags, `ear-tag`, that reads no camera until one is switched on on the Identities page.

[Individuals](ARCHITECTURE.md#individuals) explains how it works and why.

### Runtime and health

- `onnx.provider` requests an installed execution provider; `onnx.winml` (`true`) registers Windows ML providers in Windows ML builds; `onnx.opset` (`20`) is used for model export.
- `health` takes a `url`, `method` (`GET`), `interval` (`60`), `timeout` (`5`), and optional `headers` and `body`. Failed pings are warnings.

## Working on it

```sh
uv sync --locked --extra default
uv run --no-sync pytest tests/test_reference_flow.py
```

That test follows one event from a temporary video to a real archive, with deterministic inference and verification. It needs no camera, model download, credentials or network, and is the best place to start reading. Follow the same event through the code:

1. [CLI](src/aidetector/cli.py) and [bootstrap](src/aidetector/bootstrap.py): arguments, configuration, and construction of sources, models and destinations.
2. [Runtime](src/aidetector/runtime.py): supervises processing and delivery, including failure and shutdown.
3. [Pipeline](src/aidetector/application/pipeline.py) and [event assembler](src/aidetector/domain/events.py): batches become observations and events.
4. [Delivery](src/aidetector/application/delivery.py): cooldown, [local DINO checks](src/aidetector/adapters/dino.py), verification, [individuals](src/aidetector/adapters/individuals/follower.py) and destinations.
5. [Disk archive](src/aidetector/adapters/exporters/disk.py): the files the web application reads.

[ARCHITECTURE.md](ARCHITECTURE.md) has the structure, the ownership rules and a table of [where each kind of change belongs](ARCHITECTURE.md#where-a-change-belongs). Read [AGENTS.md](AGENTS.md) before editing. A change to configuration or to a file shared with the web application needs regenerated schemas, and a note in [MIGRATION.md](MIGRATION.md) when someone upgrading must act.

Tests use temporary media, local stand-ins for external services and a generated ONNX graph, so they exercise real OpenCV, FFmpeg, Ultralytics and ONNX behaviour without downloads. Fake only external SDK and I/O boundaries. While editing, this selection imports no model runtime:

```sh
uv run --no-sync pytest -q tests/domain tests/application tests/test_configuration.py tests/test_schemas.py
```

### Development checks

```sh
uv run --no-sync ruff check src/aidetector tests
uv run --no-sync ruff format --check src/aidetector tests
uv run --no-sync ty check src/aidetector
uv run --no-sync pytest -n logical --dist worksteal
uv run --no-sync generate-schema --check
uv build --wheel
```

`-n logical` runs the whole suite on every core. Leave it out for a few tests, which finish sooner in one process, or use `-n 4` on a computer that is busy with something else.

Ruff limits a function to complexity 10, 12 branches and 50 statements ([`ruff.toml`](../ruff.toml)); split one where that names a useful operation, never suppress the rule or raise the limit. CI runs the full suite on Linux, Windows and macOS and reports branch coverage on Linux (`coverage run -m pytest -n logical`, `coverage combine`, `coverage report`), without a percentage gate. [PERFORMANCE.md](PERFORMANCE.md) covers measuring inference.

Executables are built with [distribution/build.py](../distribution/build.py). After building one, `uv run --no-sync python -m tests.support.smoke_package /path/to/executable` runs it through a model download, tracking, verification, archives, delivery and shutdown; `--model-format pt` also checks a Torch checkpoint.

## License

AGPL; see [LICENSE](LICENSE).
