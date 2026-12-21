# AI Detector: the detector

The Python detector reads cameras or recorded media, groups YOLO observations into events, can compare them with local reviews or verify them with a vision language model, and delivers them to disk, Telegram or HTTP endpoints.

Most people use it through the [complete application](../README.md). This guide is for running it by itself and for working on it. Read [MIGRATION.md](MIGRATION.md) before replacing an existing installation.

## Run it

Use [uv](https://docs.astral.sh/uv/), which selects the Python version pinned in [`.python-version`](.python-version). All commands run from `detector/`.

```sh
uv sync --locked --no-dev --extra default
uv run --no-sync aidetector --init-config   # writes config.json; edit it
uv run --no-sync aidetector --check-config
uv run --no-sync aidetector
```

Install exactly one runtime extra per environment. They share the `onnxruntime` import name, so never combine them or use `--all-extras`.

| Extra           | Runtime                                                                             |
| --------------- | ----------------------------------------------------------------------------------- |
| `default`       | Core ML on macOS for `.pt` models; CPU Torch on Linux; standard ONNX Runtime        |
| `nvidia`        | PyTorch with CUDA 13 and ONNX Runtime GPU; needs NVIDIA driver branch 580 or newer  |
| `nvidia-cuda12` | Windows only: PyTorch with CUDA 12.6 and ONNX Runtime GPU 1.20, for an older driver |
| `windowsml`     | Windows ML runtime and Windows App SDK bindings                                     |

| Flag                              | Effect                                                                                                                                                                                               |
| --------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--init-config`                   | Writes a template; refuses to overwrite a file. A normal run never creates or repairs configuration.                                                                                                 |
| `--check-config`                  | Validates fields, bounds and source syntax without loading models, opening sources or making requests.                                                                                               |
| `--config FILE --data-dir FOLDER` | Keeps runtime data apart from the program. Relative input and model paths resolve against the configuration's folder; the data folder defaults to it and holds `detections/`, `models/` and `logs/`. |
| `--live-preview`                  | Publishes the detection boxes of the latest analyzed picture for the web application, which must share the data folder. See the [protocol](ARCHITECTURE.md#live-analyzed-pictures).                  |
| `--test-vlm FILE`                 | Checks a verifier connection with generated media, without starting detection.                                                                                                                       |
| `--control-stdin`                 | Stops gracefully on a line `stop` or on EOF from the parent.                                                                                                                                         |
| `--log-level`                     | `WARNING` hides routine activity; `DEBUG` adds per-batch details.                                                                                                                                    |

**Executables and Docker.** [Releases](https://github.com/ESchouten/ai-detector/releases) carry the application installers, and the detector inside them takes the same flags; `--version` reports the build and runtime type. The [container image](../README.md#docker) holds the detector together with the web application that starts it; `docker run --rm IMAGE python3 -m aidetector …` runs the detector by itself from `/data`. A package that passes its smoke test has not shown that every GPU provider works on every machine.

**Jetson.** The ARM64 image is for Orin and Thor with JetPack 7.2. See [Jetson](MIGRATION.md#jetson) for what has been checked on that hardware and for JetPack 6 hosts.

**Stopping and exit codes.** Ctrl+C or SIGTERM stops acquisition, flushes eligible events and drains accepted deliveries. Exit `0` is success or a graceful stop, `1` an application, verification or delivery failure, and `2` a configuration error. The detector does not restart itself.

**Logs.** Console and `logs/detector.log` in the data folder, rotating at 2 MiB with five backups. Lines name detectors by position (`[detector-2-delivery]`) and cameras by a 12-character ID, never by address. Credentials are masked, also in tracebacks; images, prompts and request bodies are never logged.

## Configuration

A minimal configuration that archives detections from a local file:

```json
{
  "detectors": [
    {
      "detection": { "source": "video.mp4" },
      "yolo": { "model": "yolo11n.pt", "confidence": 0.5, "frames_min": 3 },
      "exporters": { "disk": {} }
    }
  ]
}
```

All options are in [`config.schema.json`](../config/config.schema.json). Sources, verifier entries, model names and exporters accept one value or a list. Unknown fields, empty required lists, duplicate sources, negative durations and invalid confidence ranges fail validation.

### Input

| Setting                     | Default  | Meaning                                                                                                                                                                                           |
| --------------------------- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `detection.source`          | required | Local image or video, HTTP video, RTSP/HTTP stream, or a camera index as a string such as `"0"`                                                                                                   |
| `detection.interval`        | `0`      | Minimum seconds between sampled frames; files use media time and are not paced                                                                                                                    |
| `detection.frame_retention` | `15`     | Frames kept per live source for each evaluation: the latest is evaluated, earlier ones give context. With an interval, frames between samples are kept evenly spread, so event videos stay smooth |
| `detection.frames_width`    | `1280`   | Maximum input width; aspect ratio is kept and smaller frames are not upscaled                                                                                                                     |
| `detection.areas`           | none     | Per source, the corners of the area to watch as fractions of the picture's width and height; a detection counts only when the middle of its box is inside                                         |

- Detectors that name the **same live source string** share one camera connection and its decoded frames. Each keeps its own sampling, frame size, tracking and event rules.
- Use separate detectors for files and live streams. Files in one detector are processed in order, and each file's end closes its own event. Live captures reconnect after expected failures.

### Detection and events

| `yolo` setting          | Default                                                            | Meaning                                                                                                                            |
| ----------------------- | ------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------- |
| `model`                 | required                                                           | Local `.pt`, `.onnx` or `.engine` file, stock Ultralytics weight name, or HTTP(S) model URL                                        |
| `task`                  | `"detect"`                                                         | `"detect"` or `"segment"`; must match the model                                                                                    |
| `confidence`            | `0`                                                                | Minimum score, or a class map such as `{"person": 0.8}`; a map selects only those classes                                          |
| `imgsz`                 | `640`                                                              | Inference input size                                                                                                               |
| `frames_min`            | `3`                                                                | Matching observations an event needs; they need not be consecutive                                                                 |
| `model`                 | [DINOv2 small](https://huggingface.co/onnx-community/dinov2-small) | ONNX embedding model that says how alike two pictures are, as a path or an http(s) URL ending in `.onnx`; it runs on the processor |
| `size`                  | `224`                                                              | Side, in pixels, of the square pictures the model is given, for a model that takes pictures of any size                            |
| `visit.time_max`        | `60`                                                               | Event duration limit, from the first matching observation                                                                          |
| `timeout`               | `5`                                                                | Inactivity limit since the last match; `0` disables it                                                                             |
| `include_trailing_time` | `1`                                                                | Maximum trailing context after the last match                                                                                      |
| `cooldown`              | `0`                                                                | Per-source cooldown after acceptance, in seconds or a class map                                                                    |
| `tracking`              | `false`                                                            | `true` follows every class with the Ultralytics Tracker. A class map follows only the classes set to `true`; see below             |

`tracking` is one value for every class or a value per class, like `confidence`. With `true`, every class is followed and an object counts from the second or third picture it is in. With a map such as `{"cow": true, "mounting": false}`, the classes set to `true` are followed for the live view and identities and start no events. The other classes, set to `false` or left out, start events without being followed.

For a single segmentation model with both individuals and events, set `"task": "segment"` and `"tracking": {"cow": true}` under `yolo`. Include `cow` and the desired event classes in the confidence map, for example `"confidence": {"cow": 0.3, "mounting": 0.6, "waterbag": 0.5}`. These are example thresholds. Add `cow` to `individuals.labels` for identification.

A map uses one ByteTrack tracker per camera in place of the Ultralytics Tracker, which would hold back the classes that start events until it follows them. A cow remains visible in the live view without causing an alert. A mounting box can identify the animals it contains. A small detail such as a waterbag can raise an event on its own, but its position alone is insufficient to identify the mother.

- Standard names such as `yolo11n.pt` are downloaded by Ultralytics; model URLs are downloaded once into the cache. Prepared ONNX models, TensorRT engines and Windows ML compiled models are cached under `models/prepared/`, which can be deleted while detection is stopped. See [inference backends](ARCHITECTURE.md#inference-backends).
- An event needs `frames_min` observations containing a class outside its cooldown. Each observation counts once; context and observations containing only classes still in cooldown do not count. Approved and deliberately unvalidated events start cooldown for the classes outside cooldown, using each class's best qualifying observation. A class still in cooldown keeps its previous timer; rejected and failed events do not start cooldown.
- Without `yolo`, each sampled frame goes straight to the verifier and the exporters, and disk files it under `unclassified` unless `directory` is set.

### Local DINOv2 checks

A preset, or a detector in `config.json`, can add a local check with an image model under `dino`. No bundled preset has one yet: it waits for a trained model that was measured on farm footage. YOLO detections form an event before any verification runs. The check then looks at the strongest picture of every class in the event and at its first and last picture with a box, and judges every box in them. A local rejection skips the VLM and ordinary alerts. Disk keeps the recording by default.

**A model trained with the detector.** A model trained on the same footage as the YOLO model judges each box by itself, from the first event on. A box counts as real when any class the detector raises alerts for reaches its `confidence` (0.5 by default, or a value per class; a class left out of such a map is not judged). So one sign of a calving taken for another still counts. The event is stopped only when every box in at least three pictures was judged and none counts as real. A box of a class the model does not name is never held against the event.

Such a model is one ONNX file:

| Part                                | Contract                                                                                                                                    |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| Input                               | Float32 RGB pictures as N×3×H×W. With an open height and width, pictures are squares of `size`.                                             |
| Output `scores`                     | N×C, one probability from 0 to 1 per name, not logits. Sigmoid is preferred: softmax divides a real event over classes that look alike.     |
| Output `embedding`                  | N×D, or N×T×D with the picture's embedding first.                                                                                           |
| Metadata `names`                    | A JSON list of the C class names, spelled as the YOLO model's. Other names, such as `background`, are allowed and never make an event real. |
| Metadata `margin`                   | The share of a box's width and height added on each side of the pictures it was trained with, clipped to the frame. 0.35 without it.        |
| Metadata `mean`, `std`, `letterbox` | As for [models that recognise individuals](ARCHITECTURE.md#individuals): ImageNet's normalisation and a stretched picture without them.     |

Train it on what the detector will show it: the labelled boxes of the YOLO training set as examples of their class, and the boxes the trained YOLO model finds that match no label as examples of nothing, all cut out with the same margin. A model that breaks the contract is refused at startup with a warning, and detection continues without the check.

**The camera's own reviews.** Any model's embeddings also compare a box with previous manual reviews from the same camera in the same recordings folder, whatever class they had. That needs at least three confirmed events and three false alarms (`examples_min`), and pictures with a single box. When every sampled picture favours one side by more than `margin_min` (0.05) and reaches `similarity_min` (0.85), the reviews decide, before the model: a farm can correct the model in both directions. These are initial cosine similarity thresholds with no probability calibration. Corrections and undo affect subsequent comparisons. A model without `names`, such as plain DINOv2 Small, only compares with reviews.

`"mode": "observe"` (the default if omitted) records what the check would do without stopping anything, and `"filter"` stops events. During evaluation, check [recording exports](../web/README.md#recordings) for both suppressed false alarms and real events that were missed. The filter can make mistakes.

In `metadata.json`, `dino.source` says whether the `model` or the camera's `reviews` decided, and `dino.rule` identifies the model and the settings used for that event. Each item in `dino.samples` is one box: its time in seconds from the start of the event, its class, the model's `scores` and the similarities to confirmed events and false alarms. Inspect individual samples to see why an event was stopped.

### Verification

`vlm` takes one entry or an ordered list. Only entries with a non-null `key` run. Clearing the keys disables the VLM step and retains the prompts and models. The local check follows its preset independently.

| Field                 | Default             | Meaning                                                                                       |
| --------------------- | ------------------- | --------------------------------------------------------------------------------------------- |
| `prompt`              | required            | The question                                                                                  |
| `model`               | required with a key | A LiteLLM model name or an ordered list                                                       |
| `key`                 | `null`              | Provider API key. `""` means an unauthenticated local service, without environment-key lookup |
| `url`, `headers`      | unset               | Provider endpoint and extra request headers                                                   |
| `strategy`            | `"VIDEO"`           | `"VIDEO"` sends the event clip, `"IMAGE"` the best cropped frame                              |
| `crop_padding`        | `0.1`               | Extra crop margin                                                                             |
| `timeout`, `attempts` | `30`, `3`           | Request timeout in seconds, and attempts per model for transient failures                     |

The answer must be exactly one Boolean field, `detected`; a valid negative answer is final. Transient failures retry, invalid answers and permanent errors move to the next model, and a media encoding failure moves to the next entry. Media sent for verification has no overlays.

The outcomes are **approved**, **rejected**, **unvalidated** (no final verdict) and **failed** (no verifier could answer). A failed verification sends no notification; disk can keep it under `unvalidated` with `validation_error`.

### Delivery

Every exporter accepts `confidence`, `crop_padding` (`0.1`) and `export_rejected`, which defaults to true for disk and false for Telegram and webhooks. Destinations are attempted independently, without hidden retries.

**Disk.** `directory` is one category name under `detections/` (default: the best class); `strategy` is `"BEST"` or `"ALL"`, which also writes every event frame (non-best frames are stored as quality-85 JPEGs while the window is open). An archive is `best.jpg`, `clean.jpg`, `video.mp4` and `metadata.json` under `detections/<category>/<approved|rejected|unvalidated>/<timestamp>/`. Files are published together and an existing event is never overwritten. `metadata.json` names the camera by its 12-character ID from the logs, never by its address. The web application adds a person's `review` to `metadata.json`; the detector never writes it.

**Telegram.** Needs `token` and `chat`. `alert_every` (`1`) plays the sound on every Nth alert. `quiet` takes a `start` and `end` such as `"22:00"` and `"06:00"`, in the computer's local time: alerts in that period arrive without sound. Photos are limited to 10 MB and videos to 12 MB. Alerts carry 👍 and 👎 buttons tied to the event's `event_id`; the web application receives the reviews.

**Webhook.** Needs `url`; defaults to `method: "POST"` and `data_type: "binary"` (form fields and files), with `base64` (JSON), `none` and `file` (the first chosen picture or video as the whole body, or `body` without one) as alternatives. `headers` adds headers, `token` becomes the `Authorization` value, `body` replaces the generated content, and `data_max` limits each attachment. Payloads carry `confidence`, `timestamp`, `duration` and `validated`.

| Field                                 | Telegram     | Webhook      |
| ------------------------------------- | ------------ | ------------ |
| `include_image` (clean full frame)    | `false`      | `false`      |
| `include_plot` (annotated full frame) | `false`      | `false`      |
| `include_crop` (annotated crop)       | `false`      | `true`       |
| `include_video`                       | `true`       | `false`      |
| `video_width`, `video_crf`            | `1280`, `28` | `1280`, `28` |
| `timeout`                             | `30`         | `30`         |

### Individuals

`individuals` follows individual animals, such as cows, and says who each is, in every detector that has `yolo.tracking` on and a segmentation model (`"task": "segment"`, for example `yolo26m-seg.pt`). It is off without it, and the configuration check asks for at least one such detector.

An [identity preset](../config/README.md#identity-presets), chosen on the Identities page, fills it in: [cow.json](../config/identity/cow.json) holds a whole `individuals`. Every number of it is stated there, and the detector has none of its own: only `precision` has a value when left out.

Without `model` nothing is recognised: an individual has the name a person or a provider gave it for as long as its track lasts, in alerts too, and its pictures are collected under that name all the same, for instance to train a model with. Unnamed sightings are not listed on their own; tap an individual in the live picture or on a saved recording to name it.

| Field                 | Default  | Meaning                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| --------------------- | -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --- |
| `model`               | none     | ONNX embedding model that recognises, a local file or HTTP(S) URL; you bring your own. Its ONNX metadata may give `mean` and `std`, three comma-separated values each on the 0 to 1 scale, for the normalisation it was trained with; ImageNet's are used otherwise. A cow's picture is stretched to the model's size, unless the metadata gives `letterbox`, a grey from 0 to 255: then it keeps its proportions, centred on that grey |
| `labels`              | required | Detection classes whose tracked objects are individuals                                                                                                                                                                                                                                                                                                                                                                                 |
| `precision`           | `0.99`   | Share of names that must be right when the installation sets its naming threshold                                                                                                                                                                                                                                                                                                                                                       |
| `providers`           | optional | What else says who an individual is; `readers`, `agrigate`, `departure`, `finding`, and `cameras` are all off unless given:                                                                                                                                                                                                                                                                                                                         |
| `providers.departure` | optional | When an individual has come out of a provider's place and gets the name the provider gave there; required together with `finding` when naming individuals at places, see below                                                                                                                                                                                                                                                          |
| `providers.finding`   | optional | How the point where an individual comes out of a provider's place is found on a camera whose exit is set to `"auto"`; required together with `departure` when naming individuals at places, see below                                                                                                                                                                                                                                   |
| `providers.cameras`   | off      | How an individual comes by the name it has on another camera of the same detector, where the two see the same floor, see below                                                                                                                                                                                                                               |
| `providers.readers`   | none     | Readers of the name an individual carries on itself, such as the number on its tag, each under a name of its own, see below                                                                                                                                                                                                                                                                                                             |
| `providers.agrigate`  | off      | `{"url": …, "token": …, "exits": …}`: [Agrigate](https://github.com/ESchouten/agrigate)'s farm service, which says who is at a place such as a milking robot; `url` is `http://localhost:8099` unless given, `token` only when the service asks for one                                                                                                                                                                                 |
| `pictures`            | required | Which pictures are kept of an individual that came by a name, and the model that says how alike two of them are, see below                                                                                                                                                                                                                                                                                                              |

`pictures` holds what decides which pictures of an individual that came by a name are kept: `model`, an ONNX embedding model that says how alike two pictures are, `visit` for the pictures taken while it is followed, and `alike_max` for how unlike those already kept a picture has to be to stay. The model need not know the individuals: the bundled Cow names the public ONNX export of DINOv2 small, a general model, which is downloaded once and runs on the processor. All but `size` are required; `alike_max` in the bundled Cow is an estimate:

| `pictures` field          | Cow     | Meaning                                                                                                                                                                                                                                                                          |
| ------------------------- | ------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `visit.time_max`          | `120`   | Seconds an individual is followed after it came by a name                                                                                                                                                                                                                        |
| `visit.interval`          | `1`     | Seconds between two pictures                                                                                                                                                                                                                                                     |
| `visit.same_min`          | `0.3`   | A picture less like every picture taken before it than this, as cosine likeness, is taken to show another individual, which the tracker went on with: it and those after it are not kept. The model that recognises says how alike they are, and without one the pictures' model |
| `visit.area_min`          | `0.004` | Share of the camera's picture that its box has to cover                                                                                                                                                                                                                          |
| `visit.edge_area_min`     | `0.03`  | That share for a box that touches one edge; one that touches two is never kept                                                                                                                                                                                                   |
| `visit.covered_max`       | `0.2`   | Share of its box that may lie inside the outlines of others on a picture that is kept; one without an outline counts with its box. A picture with more of it under another is taken and not kept: it only says whether the track still shows the same individual                 |
| `visit.lost_max`          | `4`     | Seconds after a followed track was last seen in which a new track can go on under its name and with its pictures: a tracker may give an individual a new number. Only with a model that recognises; without one a new track is never taken for a lost one                        |
| `visit.lost_same_min`     | `0.6`   | How like one of that track's pictures the new track's first picture has to be for it, as the model that recognises sees them, as cosine likeness; more than `same_min`, since a new track beside it does not say by itself that it is the same individual                        |
| `visit.lost_distance_max` | `0.15`  | How far from where the track was last seen such a new track may appear, between their boxes' centres, as a share of the picture's diagonal                                                                                                                                       |
| `visit.end_away`          | `10`    | Seconds out of sight after which the following ends                                                                                                                                                                                                                              |
| `alike_max`               | `0.8`   | A picture is kept when it is less like every picture kept under its name than this, as cosine likeness                                                                                                                                                                           |

`providers.departure` holds the numbers by which an individual counts as having come out of a place that a provider such as Agrigate names individuals at, all required:

| `providers.departure` field | Cow   | Meaning                                                                                                                                                              |
| --------------------------- | ----- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `inside_min`                | `2`   | Seconds a track must still be followed after its outline came over the exit before it counts as having come out                                                      |
| `named_max`                 | `360` | Seconds before it came over the exit from which the provider's word counts                                                                                           |
| `appeared_max`              | `12`  | Seconds after it was first seen within which one whose box stays over the exit until its outline reaches it counts as first seen there                               |
| `early_max`                 | `20`  | Seconds one that came out waits for the place to say that it let it out                                                                                              |
| `repeat_max`                | `60`  | Seconds within which a repeated refusal of the same individual cancels the earlier refused track's naming and removes its stub sighting                              |

`providers.finding` holds the numbers by which the point where an individual comes out of a provider's place is found by itself, on a camera whose exit is set to `"auto"`, all required:

| `providers.finding` field | Cow    | Meaning                                                                                                                                                                                   |
| ------------------------- | ------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `columns`                 | `32`   | The picture is laid out in this many columns of cells; an individual first seen counts in its cell and the eight around it                                                                |
| `rows`                    | `24`   | And in this many rows                                                                                                                                                                     |
| `before`                  | `5`    | Seconds before the place lets an individual out from which one first seen may be it; the camera may see it leave before the place says so                                                 |
| `after`                   | `5`    | Seconds after the place identifies the next until which one first seen may be the one it let out                                                                                          |
| `waited_max`              | `600`  | Seconds after it let one out until which that one may be first seen, where the place identifies no next one sooner                                                                        |
| `lived_min`               | `3`    | Seconds a track must be followed to count as an individual first seen                                                                                                                     |
| `let_out_min`             | `10`   | How many individuals the place must have let out before its exit is looked for                                                                                                            |
| `share_min`               | `0.5`  | An exit's cell had an individual first seen in at least this share of the times the place let one out                                                                                     |
| `contrast_min`            | `10`   | And individuals are first seen there at least this many times as often in those times as in the rest of the time                                                                          |
| `recent_min`              | `20`   | The exit is also looked for among the last individuals the place let out alone, from this many on: a camera that saw none of them come out for a night finds it the next day all the same |
| `recent_max`              | `60`   | And among at most this many of them                                                                                                                                                       |
| `found_min`               | `2`    | How many times in a row, each after the place let another one out, the exit must be found before it counts                                                                                |
| `moved_max`               | `0.05` | And it lies at most this far from where it was found the time before, as a fraction of the picture's width and height                                                                     |

`providers.cameras` lets cameras on the same tracking detector share names. All three Cow presets enable it. The detector learns where the views overlap by comparing steps taken together with steps taken several seconds apart. No calibration marks are needed. Check **Identities → Across cameras** to see which views overlap. Busy hours alone are insufficient, and cameras with a long delay between feeds may never match.

When a cow walks alone through a shared area, an unnamed track can take a name given directly by a person, a reader or a milking robot on the other camera. Uncertain matches are skipped. A shared name cannot travel on to a third camera. After moving a camera, stop the detector and delete `individuals/floors.json` to relearn all overlaps. This leaves saved names and sightings intact.

Omit `providers.cameras` to disable sharing. When present it requires all ten fields below.

| `providers.cameras` field | Cow    | Meaning                                                                                                                                                                                   |
| ------------------------- | ------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `columns`                 | `32`   | Each picture is laid out in this many columns of cells; an individual stands in the cell under the middle of its box's lower edge                                                         |
| `rows`                    | `24`   | And in this many rows                                                                                                                                                                     |
| `stepped_min`             | `0.04` | How far a track must have gone on to have taken a step, as a fraction of the picture's width and height                                                                                   |
| `apart_max`               | `1`    | Seconds apart within which a step on one camera and a step on the other were taken together                                                                                               |
| `otherwise`               | `10`   | Seconds apart around which two steps are counted as not taken together, to compare with: individuals that only walk at the same times of the day step as often this far apart as together |
| `steps_min`               | `8`    | How many steps must have been taken into a cell before it can lie on the floor both cameras see                                                                                           |
| `share_min`               | `0.5`  | Fraction of the steps into each cell that must coincide directly with steps into its partner on the other camera                                                                          |
| `contrast_min`            | `3`    | Minimum ratio of coincident to delayed steps, including neighbouring cells on the other camera                                                                                            |
| `cells_min`               | `8`    | Minimum number of distinct matching cells on each camera before the two can share names                                                                                                   |
| `together_min`            | `2`    | A track without a name takes the name of a track on the other camera once each has taken this many steps together with the other on that floor, with nobody else of either camera there   |

`providers.readers` holds the readers, each under a name of its own, such as `ear-tag`: lower-case letters, digits and hyphens. A reader names under that name and its files in a sighting start with it. Each holds its two models, what counts as a name, and the numbers it works by, which are required; these are the models and values a reader of ear tags was tried with, on pictures of tags and on four hours of a camera over a pen of dry cows. The bundled Cow presets have this reader with `yolo26n-text.pt` as its finder and `"cameras": []`: it reads no camera until one is switched on on the Identities page.

```json
"readers": {
  "ear-tag": {
    "finder": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m-text.pt",
    "reader": "https://github.com/ultralytics/assets/releases/download/v8.4.0/PP-OCRv6_medium_rec.onnx",
    "size": 1600,
    "pattern": "(\\d{4})\\d?",
    "interval": 0.5,
    "height_min": 8,
    "reach": 2,
    "finder_confidence": 0.03,
    "confidence": 0.9,
    "reads_min": 2,
    "kept_max": 16
  }
}
```

| Reader field        | Tried with   | Meaning                                                                                                                                                                                       |
| ------------------- | ------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `finder`            |              | Text detector of Ultralytics that finds the words in a camera's picture, as a `.pt` file or a link to one                                                                                     |
| `reader`            |              | Recognition model of PP-OCR that reads a word, as an ONNX file or a link to one                                                                                                               |
| `size`              | `1600`       | Pixels of its longer side at which a picture is shown to the finder                                                                                                                           |
| `pattern`           | `(\d{4})\d?` | Optional: a regular expression the whole of a read has to match to count; its first group, when it has one, is the name, so this one leaves out a check digit. Every read counts unless given |
| `interval`          | `0.5`        | Seconds between two looks at a camera's picture                                                                                                                                               |
| `height_min`        | `8`          | Pixels high the characters of a word have to stand in the picture; smaller ones read as noise                                                                                                 |
| `reach`             | `2`          | How far outside an individual's outline a word may be and still hang on it, in heights of the word; every other individual's outline must be more than this further from it                   |
| `finder_confidence` | `0.03`       | How sure the finder must be of a word                                                                                                                                                         |
| `confidence`        | `0.9`        | How sure the reader must be of the character of a name it is least sure of, for the read to count                                                                                             |
| `reads_min`         | `2`          | Pictures a name must be read on so, to be the individual's name                                                                                                                               |
| `kept_max`          | `16`         | The tallest words read on a track that are kept as pictures                                                                                                                                   |
| `cameras`           |              | Optional: the camera sources whose pictures it reads, of those a detector follows the individuals on; all of them unless given. An empty list reads none, and its models are not opened       |

- Each track of those classes is saved once as a sighting, a few seconds after it appears: its best pictures, with the object's outline; recognition looks only inside the outline, under `individuals/sightings/` in the data folder. While the track is still in view, a picture every few seconds is added to what the sighting knows of the individual, so a name given once also covers her other sides. People name sightings in `individuals/names.json`; a name covers every sighting given it, from every camera. Unnamed sightings are kept only while a track stays live (with a 30-minute grace hold) or while a saved recording still references them, and `discarded` entries in `names.json` are removed immediately; named sightings are kept until deleted.
- With `--live-preview`, the live boxes carry each track's sighting and name, so a person can name an individual straight from the camera picture.
- Two tracks seen in the same picture are never recognised as the same individual.
- Alerts show `412` for a recognised individual and `412, 233 or 87?` when the names are only suggested. `metadata.json` lists them under `individuals`, or the reason they could not be recognised under `individuals_error`.
- A detector that follows no individuals itself, such as one that finds a mounting, gets them from a detector that does on the same camera: its alerts show the individuals that were at least half inside its boxes.
- The picture with boxes (`include_plot`, and `best.jpg` of a recording) also shows each individual's own box with its name, or its likeliest name with a question mark, where it was in that picture.
- With a reader under `providers.readers`, the name an individual carries on itself, such as the number on its ear tag, is read from a camera's picture as the camera gives it. The words in the whole picture are found every `interval`, and a word is read when it hangs on a saved track: the individual whose outline is nearest to it, with every other's clearly further away. A cow shows her tag readably for only moments, so looking twice a second named about twice as many cows as once every two seconds; the finder runs on the installation's accelerator, as the detector's model does, and `yolo26n-text.pt` in its place named nearly as many in half the time or less. A reader gets the picture before it is shrunk to `detection.frames_width`, which the rest of the detector works with, so reading asks for a camera's main stream and individuals close by, and for no other width: an ear tag has to be about 40 pixels high or more, its digits then standing about 11. A name the reader is sure of on two pictures is the track's name, as a provider's is, and nobody needs to confirm it; a person who names it otherwise is believed above the reader. With `providers.agrigate` a read counts only when one animal of the herd carries it, as its work number or the end of its life number, and the track is named by that animal's number. The sighting keeps the picture it was read from, and the words the reader read as pictures.
- With `providers.agrigate`, a place that knows who is there names individuals by itself. Configure each `(camera, place)` pair under `exits`, either by marking where individuals come out as a point (`[x, y]` fractions of the picture's width and height) or with `"auto"` to find that point automatically:

  ```json
  "providers": {"agrigate": {"exits": {"rtsp://…": {"Robot 1": [0.45, 0.4]}}}}
  ```

  An individual first seen with its box over the exit point (or coming over it within `appeared_max`) whose segmentation outline reaches that point, and that is still followed `inside_min` later while the place was not busy with a visitor, gets the name of the individual the place let out (served or refused). Only places configured under `exits` for a camera are watched there (multiple places on one camera and one place on multiple cameras are both supported). Setting a place to `"auto"` (`"exits": {"rtsp://…": {"Robot 1": "auto"}}`) has the detector find that point by itself on that camera, from where the individuals the place lets out are first seen, once it has let out ten, and keep it in `exits.json` beside the sightings. Over days every individual that visits the place so gets pictures with her name, without anyone typing it, and provider-named sightings participate in threshold calibration once enough sessions exist. The farm service has to run on this computer or on one whose clock agrees with it.

- However a track comes by its name, from a provider, from a reader or from a person who names it on the live picture, it has that name for as long as it is tracked. It is followed for the next two minutes and a picture of it is taken every second, none while another individual is against it; those that are unlike the pictures already kept under the name are kept under it, with who gave it, so they come to show its sides, lights and places. Nothing else limits how many a name has. A person's name stands above a provider's. When a track's name changes, the pictures kept of it under the name before lose that name and wait to be named.
- Recognition starts once the named sightings come from at least two days, the least from which an installation can check its own threshold; until then alerts only suggest names. See [individuals](ARCHITECTURE.md#individuals) for the model contract, the files and the scoring.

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
4. [Delivery](src/aidetector/application/delivery.py): cooldown, [local DINO checks](src/aidetector/adapters/dino.py), verification, [individuals](src/aidetector/adapters/individuals/register.py) and destinations.
5. [Disk archive](src/aidetector/adapters/exporters/disk.py): the files the web application reads.

[ARCHITECTURE.md](ARCHITECTURE.md) has the structure, the ownership rules and a table of [where each kind of change belongs](ARCHITECTURE.md#where-a-change-belongs). Read [AGENTS.md](AGENTS.md) before editing. A change to configuration or archive metadata needs regenerated schemas, and a note in [MIGRATION.md](MIGRATION.md) when someone upgrading must act.

Tests use temporary media, local stand-ins for external services and a generated ONNX graph, so they exercise real OpenCV, FFmpeg, Ultralytics and ONNX behaviour without downloads. Fake only external SDK and I/O boundaries. While editing, this selection imports no model runtime:

```sh
uv run --no-sync pytest -q tests/domain tests/application tests/test_configuration.py tests/test_schemas.py
```

### Development checks

```sh
uv run --no-sync ruff check src/aidetector tests
uv run --no-sync ruff format --check src/aidetector tests
uv run --no-sync ty check src/aidetector
uv run --no-sync pytest
uv run --no-sync generate-schema --check
uv build --wheel
```

Ruff limits a function to complexity 10, 12 branches and 50 statements ([`ruff.toml`](../ruff.toml)); split one where that names a useful operation, never suppress the rule or raise the limit. CI runs the full suite on Linux, Windows and macOS and reports branch coverage on Linux (`coverage run -m pytest`, `coverage combine`, `coverage report`), without a percentage gate. [PERFORMANCE.md](PERFORMANCE.md) covers measuring inference.

Executables are built with [distribution/build.py](../distribution/build.py). After building one, `uv run --no-sync python -m tests.support.smoke_package /path/to/executable` runs it through a model download, tracking, verification, archives, delivery and shutdown; `--model-format pt` also checks a Torch checkpoint.

## License

AGPL; see [LICENSE](LICENSE).
