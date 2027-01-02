# Configuration and presets

## Who owns which file

Settings live in the data folder, outside the installed program. The [user guide](../README.md#good-to-know) lists its location per system.

| File or folder | Holds | Owner |
| --- | --- | --- |
| `config.json` | Everything a person sets, for the detector and its server | The [configuration models](../detector/src/aidetector/configuration/); only the server's [settings](../detector/src/aidetector/server/settings/) write it |
| `app.json` | What the server notes about this computer: whether it has to watch, the devices that may connect, where alerts to a phone go and the key that signs them, its port and the outages it told about | The server's [notes](../detector/src/aidetector/server/notes.py) |
| `presets/` | Optional presets of this installation: detector files in it, [identity](#identity-presets) files in `presets/identity/`, [kinds](#kinds) in `presets/kind/` | The server's [presets](../detector/src/aidetector/server/settings/presets.py), which only read them |

The three schemas in this folder are generated from the Python code:

| Schema | Describes | Generated from |
| --- | --- | --- |
| `config.schema.json` | `config.json` | The configuration models |
| `contract.schema.json` | The other files and messages that the detector and its server share | The [contract](../detector/src/aidetector/contract/__init__.py) |
| `api.schema.json` | What the app asks of the server, and is told | The [server's API](../detector/src/aidetector/server/api/); the app's `ApiTest` checks [its own types](../app/ARCHITECTURE.md#tests) against it |

After a change of the Python code, from the repository root:

```sh
uv run --project detector --no-sync generate-schema --output-directory config
```

With `--check` it says whether they are still right, without writing; CI does the same.

## How `config.json` is laid out

Everything is told once, under an ID, and used by that ID:

| Part | Holds | Used by |
| --- | --- | --- |
| `cameras` | Each camera's name and address, what it sees of an identity provider's places (`exits`) and what reads it (`readers`) | `detectors.<id>.cameras`, which may add the `area` to watch |
| `recipients` | A bot and chat on Telegram, with its quiet hours | `exporters.telegram[].recipient` |
| `ai_connections` | An AI model and how to reach it | `vlm[].connection`; a question without one waits |
| `alarm` | The phone alarm's ntfy topic | `exporters.alarm: true` |
| `detectors` | What each detector watches, looks for, asks and sends, the `kind` of individual its detections are about, such as `cow`, and the `facts` its alerts tell of them | |
| `individuals` | How the individuals of each kind are told apart, under the kind's ID, such as `cow` | |
| `providers` | The systems that know individuals, such as Agrigate | |

An ID is up to 32 lowercase letters, digits and dashes. The app makes them up; any word will do when you write the file yourself. A camera's recordings and names are kept under its ID, so keep the ID when its address changes. The detector refuses a file that uses an ID it does not hold, and one with the same address twice.

Settings saved by version 1.0, in `config.json` and `app.json`, are converted when the server first starts. The files as they were stay beside them, ending in `.version-1.0`. Without the server, [convert them by hand](../detector/MIGRATION.md#settings-of-version-10).

## Presets

Each JSON file in [detector/](detector/) is a preset. The filename without `.json` is its ID, and dashes, underscores, dots and spaces separate the words of its name: `cow-catcher.json` appears as **Cow Catcher**, or as what it detects when its [kind](#kinds) says that. There is no catalogue, description or default; adding a bundled preset means adding a file.

A second file named after a preset, with a mode before `.json`, is one of that preset's modes, named the way presets are: `calving-catcher.low-power.json` is Calving Catcher's mode `low-power`. It is not listed as a preset of its own: the app offers it under **Variant**, where **Standard** is the preset's own file, `low-power` is **Lighter**, and another mode is called what its [kind](#kinds) says under `modes`, or else after its file. A new detector starts in that.

The file of a mode holds only what it changes and is laid over the preset's own file, setting by setting, so a newer model in `calving-catcher.json` is in every mode. This is all of `calving-catcher.low-power.json`. It looks every 5 seconds instead of every second and needs 5 matching pictures instead of 10 for every sign of a birth, which asks less of the computer and notices an event later.

```json
{
    "detection": { "interval": 5 },
    "yolo": { "frames_min": { "waterbag": 5, "legs": 5, "head": 5, "body": 5, "calf": 5 } }
}
```

Cow Catcher looks 5 times a second and needs 3 matching pictures. Its mode `cow-catcher.two-cows.json`, **Two cows** in the app, is a trial: it takes a mounting from a confidence of 0.7 instead of 0.88, but only when the model that follows cows sees [two of them in the box](../detector/README.md#what-a-box-must-hold).

A preset may include a `dino` block; no bundled preset has one yet. The preset controls local filtering independently of the optional VLM connection. The detector processes `yolo` first, then checks eligible events with `dino`, then calls the configured `vlm` only for events that continued. See [local DINOv2 checks](../detector/README.md#local-dinov2-checks).

A mode file without a preset of that name is an ordinary preset. Version 1.0 expects a whole preset in every file and skips the file of a mode: a detector that follows one keeps the settings it has until AI Detector is updated. It skips the file only because of a `yolo` without a model, so a mode's file always has something under `yolo`.

A preset is one entry of `detectors` in the [configuration schema](config.schema.json), without what each installation chooses for itself: its name, its cameras, whom it alerts and which AI it asks.

`classes_off` in a preset names the classes of its model that a detector does not look for at first, such as `tail_up` of Calving Catcher; a person switches each on or off with the detector. The app has a switch for every class that `yolo.confidence` names, so name each there. A class that means something else than the others can have a question of its own: a `vlm` entry with `classes`. `yolo.individual_cooldown` says which classes are one step of an individual, so that a known one alerts once per step.

`exporters.telegram` in a preset is a single object and may set only some Telegram settings, such as `{ "include_video": false, "alert_every": 3 }`. Each Telegram alert of a detector that follows the preset takes them in place of the defaults. A detector takes them when it is saved in the app, when it is given a recipient, and when the preset changes them, even if nothing else in the preset changed. One that is changed in an alert, under **Settings as text**, [stays](#saved-detectors).

### Presets of one installation

Create a `presets/` folder in the data folder, beside `config.json`, and put detector JSON files directly in it. The app offers them from then on.

A local folder with detector files replaces the bundled and the published choices: copy the bundled files into it to keep them. Such copies are yours, and nothing published updates them. No folder, or one without detector files, gives the bundled presets. The app names a file that is not right; it is never replaced by something else.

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

A preset can ask an AI to check without choosing a service. The question waits until one is connected:

```json
{
  "vlm": {
    "prompt": "Does the video show a person entering the building?",
    "strategy": "VIDEO"
  }
}
```

## Saved detectors

Choosing a preset copies its settings into the saved detector, which then follows that preset. When the server starts, and once a day after that, it looks for the preset's newest version: in the installation's own `presets/` folder when it has one, otherwise in [`config/detector/` on the `main` branch](https://github.com/ESchouten/ai-detector/tree/main/config/detector). When its detection settings have changed, as when it names a newer model, it first downloads that model while watching goes on. Then the detector takes the settings and starts again with them. Its cameras, delivery settings, AI connection, question, the classes that are off and the settings of the preset that were changed stay as saved; a class that is new to it begins as the preset has it and brings its question. When the preset has no question any more, the detector asks none either. Without an internet connection nothing changes, and renaming or removing a preset file changes nothing that is saved.

Publishing is therefore a change to a file in `config/detector/` on `main`: every detector that follows that preset and updates automatically has it within a day, without a new release. [Identity presets](#identity-presets) and [kinds](#kinds) are published the same way. A version that cannot use a file leaves it out. Versions from before presets were followed read the same folder when a detector is added. Test builds, release candidates and development keep the presets they were built with. `AIDETECTOR_PRESETS_URL` names another place, with a folder listing in GitHub's format at `detector`, `identity` and `kind` under it, or nothing to switch this off.

- A detector keeps following its preset when its settings change. A setting that is changed, under **Settings as text** or in `config.json` itself, stays as it is and all others go on following: Cow Catcher with a confidence of 0.8 gets the next model and keeps 0.8, and an alert of Calving Catcher with `include_video: true` keeps its video. The page of the detector names what was changed. Switching **Keep changed settings** off there undoes it, as does choosing another preset or variant.
- A detector that is given another model follows no preset any more, since the other settings belong to the model. It keeps its settings until a preset is chosen again.
- A detector that follows a preset names it under `preset`: its `id`; its `mode`, such as `low-power`, whose file it takes newer settings from; the `version` of the detection settings it was given; once some of those are changed, what the preset gave for them under `original`, with `null` for nothing; and what it gave for Telegram alerts under `telegram`. The settings in use are in the detector itself, so it runs without the preset's file:

  ```json
  "preset": { "id": "cow-catcher", "version": "b5a1…", "original": { "yolo": { "confidence": 0.88 } } },
  "yolo": { "model": "https://…/cowcatcherV17.2.pt", "confidence": 0.8, "frames_min": 3 }
  ```

- A class that a newer version of the preset no longer names goes with all that was set for it. Keep the names of a model's classes in its next version all the same: a person may have named them where the preset has one value for all, and a detector does not start with a class that its model does not have.
- **Use better models automatically** switches following off for one detector: `auto_update: false` keeps it on the settings it has. It stays linked to its preset and follows again when that is turned back on.
- A new detector takes the preset's recording and delivery defaults. An existing detector keeps its delivery settings when another preset is applied.
- A detector can watch several cameras, and a camera can be watched by several detectors. Telegram recipients are assigned to detectors and apply to every camera of that detector.
- A detector can watch part of a camera's picture: `area`, under that camera in the detector's `cameras`, holds its corners as fractions of the picture's width and height, and a detection counts only when the middle of its box is inside. The app draws it, and it stays when a preset updates the detector.
- The first AI service that is connected gets the questions that were waiting for one. **No check** leaves a question without a connection.

## Identity presets

Each JSON file in [identity/](identity/) is an identity preset, named like a detector preset and with modes like one: `cow.json` is what **Recognise cows** turns on, under **Settings → Experimental**, and `cow.low-power.json` is its mode `low-power`. The file holds two parts of the [configuration schema](config.schema.json):

- `individuals`: under the ID of the kind it is for, such as `cow`, the classes whose tracked objects are of that kind, the model that recognises them and every number that depends on what they are. A preset is for one kind; several kinds are followed side by side, each with its own preset. The [detector's guide](../detector/README.md#individuals) introduces its parts and the schema describes each number. None is fixed in the program, and none is filled in when a file leaves it out.
- `detector`: the detector that follows and outlines them, as a detector preset holds one, with `"tracking": true` and `"task": "segment"`. Choosing the preset asks which cameras follow the individuals, and in which part of each picture, and adds that detector on them. It is changed and removed only where recognising is set. A preset without `detector` needs a detector of the installation's own that follows and outlines.

`cow` follows cows with a small model of its own: YOLO26n with one class, trained on cows from above and from the side and on pictures without any. These come from MooTrack360 and MmCows, which allow non-commercial use only, from COLO, COCO, Open Images, iNaturalist, LILA's camera traps, MOUNT-Cattle, ILVO, ICAERUS and 8-Calves, and from barn recordings made for this project. On barn recordings it found more of the cows than the ordinary `yolo26l-seg.pt`, which is ten times its size, and went over to another cow less often. It looks at a camera ten times a second. `cow.low-power` looks 2.5 times a second, a quarter of the work for this model. On recordings at milking robots it recognised as many of the cows that came out by day and a quarter fewer at night, and neither gave a cow a wrong number. It takes boxes from a confidence of 0.3: a box the model is less sure of still keeps a track going, and on a recorded hour tracks then lasted about twice as long as from 0.5.

What belongs to the installation cannot come from a preset and stays when the preset changes, or when recognising is turned off: Agrigate's address and token (`providers.agrigate`), and per camera the places it sees (`exits`) and what reads it (`readers`). A reader that reads no camera, as the reader of ear tags of `cow` at first, does not fetch its models.

Choosing a preset copies its settings into its kind's part of `individuals`, whose `preset` names it as a detector's does. They follow it like a detector does: its newest settings are taken once every model it names is downloaded, unless **Use better models automatically** is off. When the mode they follow is gone, they follow the preset itself. Changing `individuals`, or the detection settings of the detector it brought, as text makes them the installation's own: no preset updates them. When a newer version can no longer read the saved `individuals`, those that follow a preset take its settings again as the server starts, and the file as it was is kept beside it, ending in `.invalid`; settings of the installation's own are never replaced.

Turning a kind off removes its part of `individuals` and the preset's detector. Sightings and names stay in the data folder.

An installation's own files go in `presets/identity/` in the data folder and replace the bundled and the published ones.

## Kinds

Each JSON file in [kind/](kind/) tells the app about one kind of individual. Its name is the ID that `individuals` and a detector's `kind` use, such as `cow`. A kind without a file works too, without a word of its own. Only `presets` and `words` have to be there. The file holds:

- `presets`: the detector presets that are about this kind, by ID, each with the facts that its alerts on Telegram tell of an individual, or of each that a doubtful one resembles, in that order. A detector made from one of these presets, or from one of its modes, gets the kind and the facts.
- `go`: those of its presets for which somebody has to go and look at once, also at night, such as a calving.
- `hints`: the classes of those presets' models that only hint at what they are about, such as a raised tail at a calving. An event with nothing else in it is called as that class, and nobody has to go and look at once.
- `best`: for a preset, from and until how many hours after it began it is best to do something about it.
- `tag`: the shape of what they wear with their name on it, such as an ear tag, a medal or a number plate. The page of one of them shows the name on it. It is the `d` of a `<path>` in an SVG of 160 by 150, with room for the name between 54 and 134 from the top, 16 from the sides. Without it the name stands on a plain card.
- `facts`, `due`, `page`, `moments` and `since`: [what there is to tell of one](#what-there-is-to-tell-of-one).
- `words`: per language, English at least, what `one` and what `many` of them are called, as a dictionary has it and as it stands within a sentence, and `a` for one that is chosen or tapped, with its article and case. The app's own sentences take these in: cow 412, Recognise cows, Choose a cow. `tasks` has the detector presets that setup offers to tick per camera, each with what it detects, which is also what the detector is then called, and its recordings with it. Setup offers the identity preset of a kind by itself once that kind is followed. `classes` has what the classes of those presets' models are called, such as a raised tail; one without a word is called as it is in the model. `modes` has for a mode of those presets the `name` that it is offered under, and `about`, what it does otherwise, for who has to choose. Presets that are about no kind are offered last: `general`, and the installation's own, such as **Entrance Activity**. `place` is where they are, as the title of that part of the app; `now` has for a preset what one is when it finds her: 412 is in heat. That goes on until a day after it was last seen, so all that is seen of her in that time belongs together. Without `now`, an event is called as its detector and stands by itself once a person saw it. `texts`, `values` and `places` are for what there is to tell.

### What there is to tell of one

A connected system can know more of somebody than a name. The file says what of that is told, in texts of its own with the fields of that system in them. For cows these are the fields that [Agrigate](https://github.com/ESchouten/agrigate/blob/main/api/openapi.yaml) gives of an animal:

```json
"texts": {
    "in_milk": "{daysInMilk:days} in milk",
    "inseminated_ago": "Inseminated {daysSinceInsemination:ago}"
}
```

**A text with a field that the system does not give of somebody is left out**, so the same file is right for a farm whose program knows less. A field is written as it is, or for a day and for a number of days alike, in one of these ways:

| In a text | Becomes |
| --- | --- |
| `{lactation}` | 3 |
| `{daysInMilk:days}` | 62 days |
| `{daysSinceInsemination:ago}` | 21 days ago, or for a day to come, in 9 days |
| `{expectedCalving:date}` | 2 January 2027 |
| `{expectedCalving:day}` | Sat 2 Jan |
| `{lastMilked:hours}` | 14 hours ago, of a moment |

- `texts`, per language: these texts by a key of your own. A language without one tells it in English.
- `values`, per language: what a field says with a word of its own, such as `"reproduction": { "pregnant": "Pregnant" }`. A word that is not there counts as not known.
- `places`, per language: what the places are called where the system knows who is there, such as `milkingRobot`.
- `facts`: what alerts can tell, by the names that `presets` uses. Each is a list of keys, and the first that can be told is. Instead of a key it can hold the text itself when that is the same in every language, such as `{reproduction}`, or `{ "when": { "reproduction": "open" }, "say": "not_inseminated" }` for those of whom that is so. Without `say`, nothing is told of them.
- `due`: what is to come, such as a calving, by the key of what it is called, the one that can wait least first. The start page lists for whom it is, and so the herd data is of use without recognising anyone. `of` has the fields with the day that it counts from, each with the text that tells it: of more of them, such as a heat and an insemination, the last counts. It is to come `after` so many days, on that day itself without it, and is told `within` so many days of that: `"after": [21, 42], "within": [-3, 3]`. `when` says what other fields have to be, each one of a list. With `"hours": true` it counts from a moment, such as the last milking, and in hours. `most` is the part of the herd for whom it can be so at most, such as `0.25`: when it is for more, nobody is told, because that says more of the system than of the cows. `presets` are the detector presets that find it: an alert of theirs in which nobody is known says whom it can be about.
- `page`: what the page of one shows, in that order: the key of what it is called, with the text for its value.
- `moments`: what the line on that page shows, besides what was detected: the key of what happened, with the field that has the day, or how many days ago it was. The line begins at the first of these, and `since` is the key of what it is then called: since calving.

A new kind, such as goats, is therefore a file here, with its detector preset in `detector/` or its identity preset in `identity/`. An installation's own files go in `presets/kind/` in the data folder, and replace the others.
