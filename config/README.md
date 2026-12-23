# Configuration and presets

## Who owns which file

Settings live in the application's data folder, outside the installed program. The [user guide](../README.md#good-to-know) lists its location per system.

| File or folder | Holds | Owner |
| --- | --- | --- |
| `config.json` | Sources, models, event rules, verification and delivery | Python [configuration models](../detector/src/aidetector/configuration.py); the web application validates with their generated schema |
| `app.json` | Camera identities and names, setup progress, saved recipients, AI connections and the language, and what stays with the installation, as the [web architecture](../web/ARCHITECTURE.md#rules) lists | Web [schema](../web/src/lib/schema.ts) and [settings store](../web/src/lib/server/configuration/store.ts) |
| `presets/` | Optional presets of this installation: detector files in it, [identity](#identity-presets) files in `presets/identity/` | Web [preset files](../web/src/lib/server/configuration/preset-files.ts) |

`config.schema.json` in this folder is generated from those models, and `contract.schema.json` from the [contract](../detector/src/aidetector/contract/__init__.py): the other files and messages that the detector and the web application share. Change the Python models, then from the repository root:

```sh
uv run --project detector --no-sync generate-schema --output-directory config
pnpm --dir web schema:generate
```

Add `--check` to the first command, or run `pnpm --dir web schema:check`, to verify without writing; CI runs both checks. The web application never keeps a second definition of either.

## Presets

Each JSON file in [detector/](detector/) is a preset. The filename without `.json` is its ID, and dashes, underscores, dots and spaces separate the words of its name: `cow-catcher.json` appears as **Cow Catcher**. There is no catalogue, description or default; adding a bundled preset means adding a file.

A second file named after a preset, with a mode before `.json`, is one of that preset's modes, named the way presets are: `calving-catcher.low-power.json` is Calving Catcher's **Low Power** mode. It is not listed as a preset of its own: the detector editor offers **Default** and the preset's modes under the preset. Default is the preset's own file, and a new detector starts in it. The low-power file differs only in `detection.interval` and `yolo.frames_min`: it analyses a picture less often, which asks less of the computer and notices an event later. Every other setting, the model first of all, is changed in both files together; a test compares them.

| Calving Catcher | File | A picture every | Matching pictures an event needs |
| --- | --- | --- | --- |
| Default | `calving-catcher.json` | second | 10 |
| Low Power | `calving-catcher.low-power.json` | 5 seconds | 5 |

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

Each JSON file in [identity/](identity/) is an identity preset, named like a detector preset and with modes like one: `cow.json` appears as **Cow** on the Identities page, with `cow.low-power.json` and `cow.high-power.json` as its modes **Low Power** and **High Power**. Choosing one there turns identities on. The file holds two parts of the [configuration schema](config.schema.json):

- `individuals`: the classes whose tracked objects are individuals, the model that recognises them and every number that depends on what they are. The [detector's guide](../detector/README.md#individuals) introduces its parts and the schema describes each number. None is fixed in the program, and none is filled in when a file leaves it out.
- `detector`: the detector that follows and outlines them, as a detector preset holds one, with `"tracking": true` and `"task": "segment"`. Choosing the preset asks which cameras follow the individuals, and in which part of each picture, and adds that detector on them. It is changed and removed only on the Identities page. A preset without `detector` needs a detector of the installation's own that follows and outlines.

The modes of **Cow** differ only in the size of the detector's model, which a test holds: `yolo26l-seg.pt`, `yolo26s-seg.pt` for Low Power, which a processor without a GPU keeps up with, and `yolo26x-seg.pt` for High Power. Each takes boxes from a confidence of 0.3: a box the model is less sure of still keeps a track going, and on a recorded hour tracks then lasted about twice as long as from 0.5.

What belongs to the installation cannot come from a preset and stays when the preset changes: Agrigate's address, token and places (`providers.agrigate`), and the cameras a reader reads. The Cow presets state `"cameras": []` for their reader of ear tags, so nothing is read and its models are not fetched until a camera is switched on.

Choosing a preset copies its settings into `config.json`, and `identity` in `app.json` records which preset gave them. Before monitoring starts, and once a day, identities take the preset's newest settings when every model it names can be downloaded, unless **Update automatically** is off. Changing `individuals`, or the detection settings of the identity's detector, in `config.json` itself makes them the installation's own: no preset updates them. When a newer version can no longer read the saved `individuals`, identities that follow a preset take its settings again as it starts, and the files as they were are kept beside them, ending in `.invalid`; settings of the installation's own are never replaced.

Turning identities off removes `individuals` and the preset's detector. The Agrigate connection and its places wait in `agrigate` in `app.json` for when identities are turned on again. Sightings and names stay in the data folder.

An installation's own files go in `presets/identity/` in the data folder and replace the bundled ones. Identity presets come with the application and are not published between its versions.
