# Configuration and presets

## Who owns which file

Settings live in the application's data folder, outside the installed program. The [user guide](../README.md#good-to-know) lists its location per system.

| File or folder | Holds                                                                                                                                                                                               | Owner                                                                                                                                 |
| -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| `config.json`  | Sources, models, event rules, verification and delivery                                                                                                                                             | Python [configuration models](../detector/src/aidetector/configuration.py); the web application validates with their generated schema |
| `app.json`     | Camera identities and names, setup progress, saved recipients, AI connections and the language, and what stays with the installation, as the [web architecture](../web/ARCHITECTURE.md#rules) lists | Web [schema](../web/src/lib/schema.ts) and [settings store](../web/src/lib/server/configuration/store.ts)                             |
| `presets/`     | Optional presets of this installation: detector files in it, [identity](#identity-presets) files in `presets/identity/`                                                                             | Web [preset files](../web/src/lib/server/configuration/preset-files.ts)                                                               |

`config.schema.json` and `metadata.schema.json` in this folder are generated. Change the Python models, then from the repository root:

```sh
uv run --project detector --no-sync generate-schema --output-directory config
pnpm --dir web schema:generate
```

Add `--check` to the first command, or run `pnpm --dir web schema:check`, to verify without writing; CI runs both checks. The web application never keeps a second detector schema.

## Presets

Each JSON file in [detector/](detector/) is a preset. The filename without `.json` is its ID, and dashes, underscores, dots and spaces separate the words of its name: `cow-catcher.json` appears as **Cow Catcher**. There is no catalogue, description or default; adding a bundled preset means adding a file.

A second file named after a preset, with a mode before `.json`, is one of that preset's modes, named the way presets are: `calving-catcher.low-power.json` is Calving Catcher's **Low Power** mode. It is not listed as a preset of its own: the detector editor offers **Default** and the preset's modes under the preset. Default is the preset's own file, and a new detector starts in it. The low-power file differs only in `detection.interval` and `yolo.frames_min`: it analyses a picture less often, which asks less of the computer and notices an event later. Every other setting, the model first of all, is changed in both files together; a test compares them.

| Calving Catcher | File                             | A picture every | Matching pictures an event needs |
| --------------- | -------------------------------- | --------------- | -------------------------------- |
| Default         | `calving-catcher.json`           | second          | 10                               |
| Low Power       | `calving-catcher.low-power.json` | 5 seconds       | 5                                |

A preset may include a `dino` block; no bundled preset has one yet. The preset controls local filtering independently of the optional VLM connection. The detector processes `yolo` first, then checks eligible events with `dino`, then calls the configured `vlm` only for events that continued. See [local DINOv2 checks](../detector/README.md#local-dinov2-checks).

A mode file without a preset of that name is an ordinary preset. Versions from before presets had modes list every mode file as a preset of its own.

A preset contains only detector settings: model, watched classes, event rules and delivery defaults. Cameras are added first, and selecting them in the detector step supplies `detection.source`. Everything else follows the [configuration schema](config.schema.json).

`exporters.telegram` in a preset is a single object and may set only some Telegram settings, such as `{ "include_video": false, "alert_every": 3 }`. Each Telegram alert of a detector that follows the preset takes them in place of the defaults. `token`, `chat` and `quiet` belong to each recipient and cannot be in a preset. A detector takes them when it is saved in the editor, when it is given a recipient under Alerts, and when the preset changes them, even if nothing else in the preset changed.

### Presets of one installation

Create a `presets/` folder in the data folder, beside `config.json`, and put detector JSON files directly in it; then reload the editor. The data folder is shown on the monitoring status page under **Technical details**.

A local folder with detector files replaces the bundled and the published choices: copy the bundled files into it to keep them. Such copies are yours, and nothing published updates them. No folder, or one without detector files, gives the bundled presets. An invalid file is reported by name; it is never replaced by something else.

For example, `presets/entrance-activity.json` adds **Entrance Activity**:

```json
{
  "yolo": {
    "model": "yolo11n.pt",
    "confidence": { "person": 0.6 },
    "frames_min": 3
  },
  "exporters": { "disk": { "directory": "entrance" } }
}
```

A preset can prepare verification without choosing a provider. The question waits until an AI connection is saved:

```json
{
  "vlm": {
    "key": null,
    "prompt": "Does the video show a person entering the building?",
    "strategy": "VIDEO"
  }
}
```

## Saved detectors

Applying a preset copies its settings into the saved detector, which then follows that preset. Before monitoring starts, and once a day while the application runs, the application looks for the preset's newest version: in the installation's own `presets/` folder when it has one, otherwise in [`config/detector/` on the `main` branch](https://github.com/ESchouten/ai-detector/tree/main/config/detector). When its detection settings have changed, as when it names a newer model, and that model can be downloaded, the detector takes them and monitoring restarts with them. Its cameras, delivery settings, AI connection and question stay as saved. Without an internet connection nothing changes, and renaming or removing a preset file changes nothing that is saved.

Publishing is therefore a change to a file in `config/detector/` on `main`: every detector that follows that preset and updates automatically has it within a day, without a new release. A preset that some version of the application cannot use is ignored by that version. Versions from before presets were followed read the same folder when a detector is added. Test builds, release candidates and development keep the presets they were built with. `AIDETECTOR_PRESETS_URL` names another folder listing in GitHub's format, or nothing to switch this off.

- A detector keeps following its preset when its own name, cameras or delivery settings change. Changing its detection settings, in the editor, under Advanced or in `config.json` itself, makes it a custom detector: it keeps its settings and no preset updates it. Choosing the preset again makes it follow once more.
- **Update automatically** in the detector editor switches following off for one detector: `autoUpdate: false` in `app.json` keeps it on the settings it has. It stays linked to its preset and follows again when the switch is turned back on.
- `mode` in `app.json`, such as `low-power`, says that the detector follows that mode of its preset: it takes newer settings from the mode's file. A detector that no longer follows its preset loses it.
- `presetVersion` in `app.json` records which detection settings the preset gave. It is how the application tells a detector that still follows from one that was changed.
- A new detector takes the preset's recording and delivery defaults. An existing detector keeps its delivery settings when another preset is applied.
- A detector can watch several cameras, and a camera can be watched by several detectors. Telegram recipients are assigned to detectors and apply to every camera of that detector.
- A detector can watch part of a camera's picture: `detection.areas` gives, per source, the corners of that area as fractions of the picture's width and height, and a detection counts only when the middle of its box is inside. The area is drawn in the detector editor, stays with the camera when its address changes, and is kept when a preset updates the detector.
- Saving an AI connection fills in the detectors whose preset question was waiting for one. Detectors that already have a model or connection are not reassigned. Turning verification off clears the keys and keeps questions and models.

## Identity presets

Each JSON file in [identity/](identity/) is an identity preset, named like a detector preset and with modes like one: `cow.json` appears as **Cow** on the Identities page, with `cow.low-power.json` and `cow.high-power.json` as its modes **Low Power** and **High Power**. Choosing one there turns identities on. The file holds, under `individuals`, that part of the [configuration schema](config.schema.json): the classes whose tracked objects are individuals, the model that recognises them, and what else says who one is, such as a reader of the number on its tag. Beside it the file can hold `detector`, the detector that follows and outlines them:

```json
{
  "individuals": {
    "labels": ["cow"],
    "pictures": {
      "model": "https://huggingface.co/onnx-community/dinov2-small/resolve/ef1fb1005bfd7768839d18080f7038b403506f87/onnx/model.onnx",
      "size": 224,
      "visit": {
        "time_max": 120,
        "interval": 1,
        "same_min": 0.3,
        "area_min": 0.004,
        "edge_area_min": 0.03,
        "covered_max": 0.2,
        "lost_max": 4,
        "lost_same_min": 0.6,
        "lost_distance_max": 0.15,
        "end_away": 10
      },
      "alike_max": 0.8
    },
    "providers": {
      "departure": {
        "inside_min": 2,
        "named_max": 360,
        "appeared_max": 12,
        "early_max": 20,
        "repeat_max": 60
      },
      "finding": {
        "columns": 32,
        "rows": 24,
        "before": 5,
        "after": 5,
        "waited_max": 600,
        "lived_min": 3,
        "let_out_min": 10,
        "share_min": 0.5,
        "contrast_min": 10,
        "recent_min": 20,
        "recent_max": 60,
        "found_min": 2,
        "moved_max": 0.05
      },
      "cameras": {
        "columns": 32,
        "rows": 24,
        "stepped_min": 0.04,
        "apart_max": 1,
        "otherwise": 10,
        "steps_min": 8,
        "share_min": 0.5,
        "contrast_min": 3,
        "cells_min": 8,
        "together_min": 2
      }
    }
  },
  "detector": {
    "yolo": {
      "model": "yolo26l-seg.pt",
      "task": "segment",
      "tracking": true,
      "confidence": 0.3
    }
  }
}
```

- That is the bundled **Cow**. It names the default ONNX model used for recognition; which pictures differ says `pictures.model`, the public ONNX export of DINOv2 small, which is downloaded once and runs on the processor. Its modes differ in the size of the detector's model: `yolo26l-seg.pt`, `yolo26s-seg.pt` for Low Power, which a processor without a GPU keeps up with, and `yolo26x-seg.pt` for High Power. Each takes boxes from a confidence of 0.3: a box the model is less sure of still keeps a track going, and on a recorded hour tracks then lasted about twice as long as from 0.5, with every size of the model.
- A preset states its numbers itself: `labels` and `pictures` (with its model and every number but `size`) are required, and every number of `providers.departure` and `providers.finding` is required when the preset names individuals at places (both must be set together), as the [detector's guide](../detector/README.md#individuals) lists them. None is fixed in the program and none is filled in when a file leaves it out, so changing a number is changing the file, in the preset and each of its modes alike, which a test compares. `pictures` says which pictures of a named individual are kept: the model that says how alike two pictures are, with the size of the pictures it is given, how long it is followed and what ends that, how often a picture is taken, what happens when another individual touches it or the tracker loses it, and how unlike those already kept a picture has to be. `providers.departure` says when an individual has left a place where a provider says who is, and gets that name.
- `providers.cameras` learns which views of the same tracking detector overlap. An unnamed track walking alone in that area can receive a name given directly on the other camera. All three Cow presets include it. See [the detector settings](../detector/README.md) for the thresholds and how to reset the learned areas.
- `providers.readers` holds readers of the name an individual carries on itself, such as the number on its ear tag, each under a name of its own: `"readers": {"ear-tag": {…}}`. A reader has the links to its two models, `finder`, a text detector of Ultralytics, and `reader`, a recognition model of PP-OCR, optionally the `pattern`, a regular expression, that a read has to match, and the eight numbers it works by, which are required with it. Its `cameras` are the cameras it reads, which the installation chooses: the Cow presets state `"cameras": []`, so nothing is read, and the reader's models are not fetched, until a camera is switched on under **Names read from the picture** on the Identities page. The switches there are saved together, since saving restarts monitoring.
- `detector` holds what a detector preset holds, and its model must follow and outline: `"tracking": true` and `"task": "segment"`. Choosing such a preset asks which cameras follow the individuals, and in which part of each picture, and adds that detector on them, named after the preset; `identity.detector` in `app.json` names it. It is listed under Detectors and is changed and removed only on the Identities page. Turning identities off, or choosing a preset without `detector`, removes it. Removing the last camera it watches turns identities off.
- A preset without `detector` needs a detector of the installation's own that follows and outlines. Until one watches a camera, the Identities page lists that as still to do.
- `providers.agrigate` cannot be in a preset: its address, token and the places marked in camera pictures belong to the installation, as cameras and recipients do for a detector. They are set on the Identities page and stay when the preset changes.
- Choosing a preset copies its settings into `individuals` of `config.json`, and `identity` in `app.json` records the preset and which settings it gave. Before monitoring starts, and once a day, identities take the preset's newest settings when every model it names can be downloaded, unless **Update automatically** is switched off where the preset is chosen (`identity.autoUpdate` is then `false`); they then keep the settings they have until it is switched on again or another preset or mode is chosen. Changing `individuals` in `config.json` itself, or the detection settings of the identity's detector, makes them the installation's own: no preset updates them. The cameras a reader reads are not such a change, as Agrigate's connection is not: they stay as chosen when the preset gets newer settings or another preset or mode is chosen. When a newer version of the application can no longer read the saved `individuals`, identities that follow a preset take its settings again as it starts; the cameras, those a reader reads and Agrigate with its places stay, and the files as they were are kept beside them, ending in `.invalid`. Settings of the installation's own are not replaced: the application then asks to correct them or to restore the last valid ones.
- Turning identities off removes `individuals`. The Agrigate connection and its places move to `agrigate` in `app.json` and come back when an identity preset with place rules (`departure` and `finding`) is turned on again. Sightings and names stay in the data folder.
- An installation's own files go in `presets/identity/` in the data folder and replace the bundled ones; the bundled detector presets stay unless `presets/` itself holds detector files, as [above](#presets-of-one-installation). Identity presets come with the application and are not published between its versions.
