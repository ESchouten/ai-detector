# Web application architecture

A page calls a remote handler; the handler validates the request and calls a concrete server service; the service owns files or a process. Components do not know where files live or how a process is started.

The three pages people use every day are `routes/(admin)/detections` (Recordings), `streams` (Cameras) and `detectors`. `/setup` is first-run guidance only, in three steps: connect the cameras with the same `camera-add.svelte`, tick per camera what to watch for, and connect the systems that know the individuals, choose who gets the alerts and start. A detector made there is called what was ticked, as the [kind's file](../config/README.md#kinds) words it.

```mermaid
flowchart LR
    UI["Pages and editors"] --> Remote["Remote handlers"]
    UI --> Models["Shared types and validation"]
    Remote --> Config["ConfigurationStore"]
    Remote --> Runtime["ManagedDetector"]
    Remote --> Archive["DetectionArchive"]
    Remote --> Cameras["Camera discovery and checks"]
    UI --> Routes["Camera-check and media routes"]
    Routes --> Cameras
    Routes --> Media["Archive media and previews"]
    Config --> Files["SettingsFiles"]
    Config --> Runtime
    Archive --> Disk["Recording archive"]
    Media --> Disk
    Media --> FFmpeg
    Cameras --> FFmpeg
    Runtime --> Process["Detector process"]
```

There are no domain, use-case or port folders here, because this application mostly coordinates files and processes. Concrete services and small shared models express its boundaries; the event rules live in the detector.

## Where a change belongs

Paths are relative to `src/` for code and `tests/` for tests.

| Concern                                             | Read first                                                                                                   | Tests                                                                               |
| --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------- |
| Request and settings validation                     | `lib/configuration.ts`, `lib/schema.ts`                                                                      | `configuration.test.ts`                                                             |
| Files and messages shared with the detector         | `lib/server/contract.ts`, `lib/generated/contract.ts`                                                        | `contract.test.ts`                                                                  |
| Settings use cases and their order                  | `lib/server/configuration/store.ts`                                                                          | `configuration.test.ts`, `settings.test.ts`                                         |
| Camera, detector, alert and connection edit rules   | `lib/server/configuration/cameras.ts`, `detectors.ts`, `alerts.ts`, `ai-connections.ts`                      | `camera-configuration.test.ts`, `alerts.test.ts`, `ai-check.test.ts`                |
| What setup asks for each camera                     | `lib/server/configuration/tasks.ts`, `lib/components/setup-detection.svelte`                                 | `tasks.test.ts`                                                                     |
| Settings file, its recovery snapshot, version 1.0's | `lib/server/configuration/settings-files.ts`, `version-1-0.ts`                                               | `configuration.test.ts`, `version-1-0.test.ts`                                      |
| Notes about this computer                           | `lib/server/installation-notes.ts`                                                                           | `settings.test.ts`, `device-access.test.ts`                                         |
| Presets and following them                          | `lib/server/configuration/preset-files.ts`, `presets.ts`, `published-presets.ts`, `followed-presets.ts`      | `preset-files.test.ts`, `published-presets.test.ts`, `followed-presets.test.ts`     |
| Starting, stopping and restarting the detector      | `lib/server/managed-detector.ts`, `detector-preparation.ts`, `nvidia-runtime.ts`                             | `runtime.test.ts`, `runtime-recovery.test.ts`, `nvidia-runtime.test.ts`             |
| What counts as monitoring                           | `lib/server/runtime-status.ts`, `lib/monitoring.ts`                                                          | `runtime-status.test.ts`, `monitoring.test.ts`                                      |
| Telling people a camera is not watched              | `lib/server/outage-alerts.ts`, `detector-service.ts`                                                         | `outage-alerts.test.ts`                                                             |
| Recordings, reviews and playback                    | `lib/server/archive.ts`, `file-media.ts`, `lib/detections.ts`                                                | `archive.test.ts`                                                                   |
| Naming individuals                                  | `lib/server/individuals-folder.ts`, `identities-export.ts`, `lib/individuals.ts`                             | `individuals.test.ts`, `exports.test.ts`                                            |
| Who is where on the floor that cameras share        | `lib/barn-map.ts`, `lib/components/barn-map.svelte`                                                          | `barn-map.test.ts`                                                                  |
| Turning identities on, places and readers           | `lib/server/configuration/followed-presets.ts`, `readers.ts`                                                 | `identity-settings.test.ts`                                                         |
| Outside systems that know individuals               | `lib/server/providers/`, from `provider.ts`                                                                  | `providers.test.ts`                                                                 |
| A kind of individual: its words and presets         | `config/kind/`, `lib/kinds.ts`, `lib/server/kinds.ts`                                                        | `kinds.test.ts`                                                                     |
| Exports, backups and diagnostics                    | `lib/server/recording-export.ts`, `settings-backup.ts`, `diagnostics.ts`, `zip-download.ts`                  | `exports.test.ts`, `settings.test.ts`, `diagnostics.test.ts`                        |
| Camera discovery, connection and test picture       | `lib/server/cameras/`, `lib/cameras.ts`, `lib/camera-batch.ts`                                               | `cameras.test.ts`                                                                   |
| Following a camera to a new network address         | `lib/server/cameras/relocation.ts`, `identity.ts`                                                            | `camera-relocation.test.ts`                                                         |
| Camera pictures and what is found on them           | `lib/live-stream.ts`, `lib/live-boxes.ts`, `lib/server/live-view.ts`, `preview-pool.ts`, `stream-preview.ts` | `live-view.test.ts`, `live-stream.test.ts`, `live-boxes.test.ts`, `preview.test.ts` |
| Detector editor and its draft                       | `lib/detector-editor.ts`, `lib/detector-draft.ts`, `lib/components/detector-editor.svelte`                   | `detector-editor.test.ts`, `detector-draft.test.ts`                                 |
| Telegram pairing and reviews                        | `lib/server/telegram*.ts`                                                                                    | `telegram-pairing.test.ts`, `telegram-reviews.test.ts`                              |
| Access from other devices                           | `lib/server/access.ts`, `device-access.ts`, `hooks.server.ts`                                                | `device-access.test.ts`                                                             |
| What a person is told when something fails          | `lib/user-error.ts`, `lib/remote-calls.ts`, `lib/hooks/attempt.svelte.ts`                                    | `configuration.test.ts`, `remote-calls.test.ts`                                     |
| Storage cleanup                                     | `lib/server/storage.ts`                                                                                      | `storage.test.ts`                                                                   |
| Navigation, look and wording                        | `lib/navigation.ts`, `lib/components/app-shell.svelte`, `routes/layout.css`, `lib/format.ts`                 | `format.test.ts`                                                                    |
| Languages                                           | `lib/locales.ts`, `lib/server/request-language.ts`, `locales/`                                               | `language.test.ts`                                                                  |
| Desktop process and network discovery               | `../desktop/`                                                                                                | `../desktop/*.test.ts`                                                              |
| Dependency direction                                | `../.dependency-cruiser.cjs`                                                                                 | `architecture.test.ts`                                                              |

Services take their dependencies as constructor arguments and are tested with Node's test runner. The few singletons are composed in small files: `configuration/index.ts`, `detector-service.ts`, `recordings.ts`, `access.ts`, `telegram-service.ts`. There is no container.

`pnpm test` runs source behavior, `pnpm test:desktop` the desktop host and `pnpm test:production` the built server over HTTP (`tests/production/`). `pnpm test:e2e` (`tests/e2e/`) drives the built server in Chrome with the real detector: setup, a camera played over RTSP by mediamtx, Cow Catcher, two Telegram recipients, and the alerts the detector sends for a real mounting. It needs Google Chrome, the detector installed in `detector/.venv` (`uv sync --extra default`) and [mediamtx](https://github.com/bluenviron/mediamtx) on the `PATH`, which plays `tests/e2e/sprong24.mp4` as the camera. Telegram is a stand-in behind a local HTTPS proxy with a test certificate authority, so neither the application nor the detector contacts Telegram; other sites, such as the model download, pass through.

## Rules

**Shared models.** `lib/generated/` holds TypeScript declarations generated from the Python-owned JSON schemas: `config.ts` for the settings and `contract.ts` for every other file and message the two programs share. `lib/configuration.ts` checks settings with Ajv against the Python schema and brings them into the one form the application works with, which `lib/schema.ts` describes: everything has a name, and what the file may leave out or write as one value is a list. `lib/server/contract.ts` reads the rest: what an earlier version left out is filled in, what is no longer used is dropped, and what is not understood is refused. The web never maintains a second definition of what the detector reads or writes.

**Remote handlers** own request validation and redirects. They call server services, never other handlers.

**Errors.** A `UserError` holds words for the person. Whoever finds what is wrong throws it, and nobody catches it on the way: `handleError` in `hooks.server.ts` answers it, and input that a schema refuses, as a 400 with those words. Every other error is a fault: it is logged there, and the page says in its own words what did not work. What a person has a page do runs through an `Attempt`, which keeps whether it is under way and what to say when it failed.

**Settings.** `ConfigurationStore` runs one settings operation at a time: read, change, check with the detector, save, apply to the running detector. The edit modules (`cameras.ts`, `detectors.ts`, `alerts.ts`, `ai-connections.ts`, `followed-presets.ts`, `readers.ts`, `tasks.ts`) are plain functions on the settings in memory; they load nothing and start nothing. `SettingsFiles` owns the file. Callers go through the store, so every edit stays inside that one sequence.

**`config.json` is what a person sets, `app.json` what the application notes about this computer.** Everything in `config.json` is told once and used by its [ID](../config/README.md#how-configjson-is-laid-out), so nothing has to be kept in step, and the detector ignores what only the web uses. The notes stay with the installation and are never backed up or recovered: `devices`, the paired ones, `monitoring`, that monitoring should resume at start, `outages`, the cameras people were warned about and since when, and `port`, where the desktop dashboard moved when another program had its port. `installation-notes.ts` reads and writes them, one change at a time; the desktop runtime writes `port` before the server starts. A note that cannot be read is no note.

**Version 1.0** kept the settings in both files, in lists that had to agree. `version-1-0.ts` turns those into the present form, for a normal start, a backup and an old recovery snapshot alike; nothing else knows of it. `SettingsFiles` saves the result as it first loads it and keeps the old files beside it, ending in `.version-1.0`.

**The detector process.** `ManagedDetector` is the only owner of the child process and serializes start, stop, apply and restart. Stopping saves the paused choice before draining, so a crash while draining cannot re-enable monitoring. While monitoring is enabled every unexpected exit is retried, after 2, 4, 8, 16 and then 30 seconds, without a limit; ten minutes of running resets the delay; pause and quit cancel it. After a quit nothing starts the detector again, also not a change of settings that was still waiting. From the fifth failure in a row the status carries the reason in `failing`, until a detector reports that it is ready or someone starts monitoring by hand; the summary then shows every step of the next attempt as a problem instead of a start. Ten minutes of running count for the delay however the process ended, so a restart for new settings is not a failure in a row. A watchdog restarts a detector whose cameras deliver frames while nothing is processed for two minutes or longer, and a ready detector that sends no status record at all for a minute, with a grace period after the computer wakes. Browser polling only observes; it never creates or restarts a process. `DetectorPreparation` owns the short-lived checks and the command line; `nvidia-runtime.ts` prepares the CUDA environment on Windows.

**Readiness comes from the detector's status records** (`runtime-status.ts`), never from log text or from the process having started. A record carries a reason, never a sentence; `status-words.ts` says it in the installation's language. Every detector of a camera must report completed processing on fresh frames. A recording or delivery failure stays attached to its own destination.

**Logs.** `logs.ts` keeps the start and the latest part of a transcript, redacted, and writes the whole of it again each time: the current monitoring attempt's at most once a minute and as soon as the detector stops or fails, since `logs/detector.log` has every line at once, and through `web-log.ts` the server's warnings and errors at most once a second. The diagnostics download does not load the settings store, so it works with broken settings.

**Cameras.** Discovery uses the ONVIF SDK; taking a picture with FFmpeg is the real check. Checks are temporary, bounded and addressed by opaque IDs; credentials never appear in a URL. A camera request only adds a view-only camera or changes an existing one, keeping its ID, detectors and alerts. Detectors are created only in the detector editor.

**Pictures.** `PreviewPool` runs one FFmpeg capture per source for all viewers and keeps only each viewer's newest picture, so a slow browser cannot hold up capture. A capture stays for twenty seconds after its last viewer left, because a new one has to wait for the camera's next keyframe. While the detector reads a camera, its pictures come [from there](../detector/ARCHITECTURE.md#live-pictures) instead, with what was found on them: `LiveView` tells the detector what someone looks at and passes on what it gives, and keeps nothing itself. All live pictures and boxes of a page travel over one connection (`/cameras/live`, in records that `live-stream.ts` writes and reads): without HTTPS a browser allows about six connections to an address, and one per camera would leave none for the rest of the page.

**Recordings.** `metadata.json` is the only file describing a recording. The detector publishes it once; the web replaces it atomically to add, change or remove `review`, and nothing else. The reviewed result decides where a recording is shown and exported, while media paths keep using the folder it is stored in. It also remembers which sightings a recording shows, so recordings can be filtered by individual under the name it has now. Reads confine paths and links to the archive. A damaged recording is skipped with a warning and the rest stay available; a review that is present but invalid is never overwritten. Telegram reviews name an event ID, never a path, and are accepted only from a connected bot and chat.

**Identities.** The detector saves each tracked individual's pictures as a sighting ([individuals](../detector/ARCHITECTURE.md#individuals)); a name belongs to its kind, and `IndividualsFolder` is the only code here that touches the folder of a kind. What a person says goes into `names.json`, whole and one change at a time: a name, a Yes to the detector's guess (`confirmed`), a provider's name taken off (`unnamed`) or a sighting to delete (`discarded`). The detector does the rest, within about a second. A Yes is kept apart from a typed name because the detector's threshold check must not ask with it. An existing name is matched whatever its capitals, and only names people gave can be changed for all their sightings at once: the next visit to a robot would bring a provider's name back. Pictures are served by sighting ID and file name only, so a request cannot leave the folder.

A number goes from one animal to another, and a life number does not. Every ten minutes `renumber` compares, by the first long number a system gives, what each individual is called with what she was called before. A heifer that gets a collar keeps the pictures she had under the number on her ear tag, and those of the cow that had the collar before her get the last day of that behind them, as in `6 (2026-12-31)`. For who changed before `numbers.json` was there, a name that nobody has now goes to the only one that carries it. That file says per sighting what it is called since; without it every name is again as it was given.

An individual on a live picture is a dot with a pill beside it (`identity-pills.svelte`), as the detector draws it in the pictures it sends: its name with a check, or up to three names it resembles with a question mark. Tapping anywhere within its outline opens the dialog that names it (`live-naming.svelte`), which shows the picture a reader read its name from. The Identities page lists the named individuals, those named on fewer than three days (`DAYS_WANTED`: with two, three and four days of naming a barn camera gave 254, 290 and 360 right names), the names whose pictures look like someone else, and what still keeps individuals from getting a name.

Where the detector drew [the floor that cameras share](../detector/ARCHITECTURE.md#tracks-and-individuals), the live page has a **Floor plan** button that shows it as a map. It is folded away until somebody asks for it, because how useful it is depends on how the cameras hang, and each device remembers which it was. `barn-map.ts` puts the individuals on it that the live pictures show, from the same boxes: a named one once, between the places its cameras show it at, the nearer camera counting for more, and one without a name only where no other camera shows someone. Each has the same pill as on the live picture (`identity-pill.svelte`), or a dot while it resembles nobody. Where pills would cover each other, `apart` moves them aside until every name can be read. Once a second everyone moves on, so what a camera sees a little differently each moment does not make them tremble.

**Outside systems.** The detector sees, the application connects. Each system that knows individuals is a plug-in in `lib/server/providers/`, Agrigate the first: a class that knows how that system is asked and what its answers mean, and gives what `Provider` asks for. `following.ts` passes on to a running detector what happens at its places and whom it knows. What it knows of an individual besides its name it gives as facts, each with what it is called and a text, a number or a date (`lib/facts.ts`). The few that an alert can tell go to the detector with whom it knows, as whole sentences in the installation's language and under IDs of the plug-in's own; a detector's `facts` say which of them its alerts tell. A system reads others itself, and when one of those refuses a changed password, names stop without anything else going wrong. `ProviderWatch` (`watch.ts`) therefore asks every minute how they go, and Recordings says so once one, or the system itself, has been away for five minutes.

**Kinds.** The application speaks of individuals in general, and its sentences take in the word of their kind where that helps: `wordsFor` in `lib/kinds.ts` makes Cow 412 and Recognise cows of `cow` and `cows`. A kind has these words in one form only, so a translation gives them a place where its language needs no article, case or gender; a sentence for which that does not go stays general. What a detector can look for has its words there too, by the classes of the model (`ofClass`). The words are in the kind's file in [`config/kind/`](../config/README.md#kinds), with the detector presets that are about it; the server keeps these in memory (`lib/server/kinds.ts`) and gives each page the words in its language, as `page.data.kinds`. Nothing outside these files and the plug-ins knows a cow from a goat. A detector made from one of those presets carries the kind as `kind`, so that its recordings do too, and what its alerts tell as `facts`; the preset files do not say these themselves, since version 1.0 refuses what it does not know.

A system's address and token are in `providers`, and the places a camera sees and the readers that read it are with that camera: a preset neither sets nor replaces them, and they go with a removed camera. The detector finds a place's exit by itself and keeps it in `exits.json`, which it reads only as it starts; so finding it again takes the entry out and restarts the detector (`forgetExit`). A place that named fewer than 30% of at least ten individuals that left it is probably marked at the wrong spot, and the page says so. The switches for readers are saved together, since each save restarts the detector.

**Exporting identities.** The Recordings page lists Identities beside its categories, and its Export button then downloads the pictures of every named individual under `photos/`, with a `manifest.json` that gives per picture its individual, camera, time, outline, class and who gave the name.

**Exports and backups** stream through `zip-download.ts` with bounded buffers and cancellation; the browser's download manager receives them. Restoring a backup replaces all settings in one step of the settings queue, checked as at a normal start, and keeps the files as they were beside the new one.

**Phone alarm.** Camera outage and recovery notices go only through the phone alarm, at normal priority, and only with `alarm.outages` on. Settings → Alerts saves this preference through the settings store without restarting the detector. Switching off clears outage memory and cancels queued retries, so enabling it again starts a fresh watch.

**Telegram.** One consumer per bot token: `telegram-service.ts` polls for reviews while the server runs, and pairing reserves the bot for its five-minute session. `telegram-inbox.ts` remembers how far each bot was read only while the server runs; Telegram keeps that position itself and delivers again only what was never confirmed. After saving a review, `telegram-reviews.ts` redraws the buttons of the pressed alert with the choice coloured; their format is the one the detector sends in `adapters/exporters/telegram.py`. Neither holds the settings queue.

**Access.** `authorizeRequest` runs before every dynamic route, remote command and media request. The dashboard on this computer is trusted when the peer and the URL host are both loopback, the request is not cross-site and it carries no proxy headers such as `X-Forwarded-For`; that decision is recorded in `locals.deviceId` and asked for with `isLocalDashboard`. Other browsers pair with a one-use code and receive a revocable cookie; only its hash is stored. A browser keeps the pictures of recordings that it showed for up to a week, also after its access is withdrawn. Reading the paired devices looks at no other setting and does not wait for the settings queue, so access and recovery keep working with broken settings or a slow detector.

**Presets** behave as the [configuration guide](../config/README.md#presets) describes; the code is in `lib/server/configuration/`. `preset-files.ts` reads a preset folder or the bundled files, which Vite embeds, and names presets and their modes from the file names (`readPresetChoices`, `presetFile`). `presets.ts` decides where the newest version of detector presets, identity presets and kinds comes from; `published-presets.ts` fetches their published folders, which are kept only in memory, and downloads the models that a newer preset names to where the detector looks for them. Settings move to that preset only then, so cameras are watched during the download and a line that keeps breaking off costs no monitoring; a model named without an address is left to the detector. `followed-presets.ts` holds the rules: `presetVersion` is a digest of the detection settings a preset gave, `noteChanges` notes the ones that were changed since whenever settings are read or saved, `followPresets` gives linked detectors the newest settings with those changes over them (`layers.ts`), `classesOff` in `lib/detector-editor.ts` keeps the classes that a person switched on or off, and `withPresetTelegram` does the same as `followPresets` with a preset's Telegram settings in each alert. The save actions read presets with `validPresets`, which gives none while a preset file is invalid. [Identity presets](../config/README.md#identity-presets) are read by the same files and followed the same way: `applyIdentity` copies one into its kind of `individuals` and puts its detector on the chosen cameras, `identityVersion` names what it gave, and `newerIdentities` finds those that moved on. Identity settings that a newer version cannot read are taken from the preset again before monitoring starts (`refitIdentity`), and the files as they were are kept as `.invalid`.

**Pages.** `app-shell.svelte` frames every page from the one list in `lib/navigation.ts`, which has the page of the individuals only while a kind is followed: that is what the switch under Settings → Experimental shows, and nothing else keeps it. The admin layout provides one polling runtime monitor through context (`hooks/runtime-status.svelte.ts`) and waits for its first status before any page renders; pages read `runtime`, `stale` and `summary` from it. `lib/monitoring.ts` turns runtime status into that summary, which the navigation, the banner and `/status` share. A polled query is read once with `await` and then followed through `query.current`: awaiting it inside `$derived` would suspend every other pending update on the page. Editors own their drafts and report completion to the page that rendered them, through callbacks such as `onSaved` and `onCancel`.

**Sending pages.** `hooks.server.ts` compresses pages and JSON for browsers on other devices, not for the dashboard on this computer. What is streamed, such as the live pictures, a ZIP file or an event stream, has another type and passes as it comes.

**Home screen.** `static/manifest.webmanifest`, its icons and the tags in `app.html` let a phone keep the application on its home screen. They are static files, because a browser fetches them without the pairing cookie. There is no service worker: a live dashboard has nothing to show offline, and a browser only allows one over HTTPS. A phone offers no way for a page to do the adding, so `home-screen-hint.svelte` offers the steps once and Settings keeps them; `lib/home-screen.ts` tells a phone or tablet without the icon from other devices. The steps themselves come from `@khmyznikov/pwa-install`, fetched only when someone asks for them: it follows what each phone and browser shows, in the phone's own language. Over plain HTTP an Android home screen can only hold a link that opens in the browser (`holdsOnlyShortcut` in `lib/home-screen.ts`), so that device gets no offer and no guide, and Settings names the browser's "Add to Home screen" menu instead.

**Camera history.** `watch-history.ts` keeps when each camera was watched in `history/` in the data folder: every change of state is a line in the file of its day, each day starts with the states it began in, and `alive` holds the last moment the server ran, so the time until the next start is closed as not running. `detector-service.ts` samples the detector's status every ten seconds. `getCameraHistory` joins the stretches with the recordings of the same period, matched to a camera by the ID the detector writes in `metadata.json`.

**Outage notices.** Every ten seconds `detector-service.ts` calls the function that `outageWatch` in `outage-alerts.ts` gives it. That function hands `OutageAlerts` the cameras that should be watched, with the phone alarm when a detector that watches it rings the alarm, and none while monitoring is paused. The cameras come from the settings, because the status loses them while the detector restarts.

- A camera not watched for five minutes is reported to its recipients, and reported again once it has been watched for a full minute. A camera that comes and goes therefore counts as away, cameras that return one after another share a message, and nobody waits more than a second minute for the others.
- Pausing forgets an outage nobody was told about; one that was reported stays until the camera is watched again, so its return is still told. Removing a camera forgets its outage.
- More than thirty seconds between two samples means the computer slept or the application did not run. Cameras then get two minutes to return before their absence is news, and from five minutes the gap itself counts as unwatched: from the last sample, or after a restart from the history's `alive`, if monitoring was switched on.
- An outage whose warning arrived is noted in `app.json`, so a restart of the application neither repeats the warning nor forgets to report the return. Anything else starts afresh: a warning that had not arrived is given again.
- `outageDelivery` sends each recipient their notices in order and tries one that fails again every minute for a day, because what stops the cameras often stops the internet too.

**Cameras that change address.** Routers often hand out addresses by themselves, so a camera can come back at another one. The same timer calls `CameraRelocation` in `cameras/relocation.ts`. A watched camera without a `device` in the settings is asked once (again after an hour if it told nothing) what tells it apart: the MAC address in this computer's neighbour (ARP) table, only for an address on its own network, and the serial number over ONVIF when it has an ONVIF address. A camera that has had no pictures for two minutes and has a `device` is searched for, at most every five minutes and for all lost cameras at once: every address of the computer's networks is spoken to on the cameras' stream ports, which fills the neighbour table, and a camera whose MAC address, or failing that ONVIF serial number, is found at exactly one other address follows it there. `relocateCameras` changes the host in the camera's source and its ONVIF address and keeps port, path, channel and login; it skips a camera that was edited meanwhile or would take another camera's source. The detector restarts as for any changed source, and the camera keeps its ID, and with it its recordings. With `alarm.outages` the phone alarm of the camera's detectors hears of the move, with the tip to reserve the address in the router. Changing a camera's source by hand forgets its `device`.

The same timer raises `aidetector:monitoring`, with the state as it is ten seconds after the start and after every change.

**Desktop.** `desktop/adapter.ts` has Bun compile the server and its files into one executable, which `desktop/application.ts` starts. `desktop/runtime.ts` binds the port before SvelteKit starts, owns the parent pipe and shutdown, and announces `aidetector.local`. The port is the single-instance lock: a second start that finds it held by an authenticated copy opens that copy's dashboard. Without `PORT` it tries port 80, then 8080 to 8089, and notes a port it moved to in `app.json`, so the address and the lock stay put. It never moves on from a port that a running copy published, because a copy that is still starting cannot answer yet. It passes the server's `aidetector:monitoring` event on to the native shell, which keeps the computer awake while monitoring is on; a shell attached to a server that was already running cannot hear it and is told to stay awake. Native menus and installers are in `distribution/`. Request handlers do not own the desktop lifecycle.

## Settings save boundary

Validation comes first: the shared schema checks every save, and the detector checks what changed for it with `--check-config`. `SettingsFiles.write` then replaces `config.json` atomically. Running two web processes on one data folder is unsupported.

`SettingsFiles` keeps the last valid settings in `config.json.last-valid`. A broken or missing file cannot overwrite it. **Recover settings** validates that snapshot, copies the current files aside with an `.invalid` suffix, and saves it through the normal path.

A settings file that cannot be read is reported by name. The `(admin)` layout's server load reads the settings before any page renders, so every page shows the same error page: the reason, **Recover settings** and the diagnostics download. A page that only failed while rendering would show nothing useful.

Once the file is saved the save has succeeded, and nobody waits until the detector has taken it over: that can take as long as its preparation, and every page reads the settings. If applying it to the running detector then fails, the failure appears in the monitoring status and the request is not rejected, so a client never retries an already created camera. A change that the detector does not use, such as a name (`forDetector` in `store.ts`), skips its check and does not restart it.

## Development

Toolchain versions are pinned as [Working on AI Detector](../CONTRIBUTING.md#local-setup) describes.

```sh
pnpm install --frozen-lockfile
pnpm dev
pnpm quality
pnpm build
pnpm test:production
pnpm test:e2e
```

What each command checks is under [quality commands](#quality-commands) and [where a change belongs](#where-a-change-belongs); translating interface text is under [languages](#languages).

| Variable                       | Effect                                                                                                                                                   |
| ------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `AIDETECTOR_DATA_DIR`          | Folder with the settings, notes and recordings. Development uses the working directory.                                                                  |
| `AIDETECTOR_EXECUTABLE`        | Detector to start and supervise. In development it is the one in `detector/.venv` unless this names another.                                             |
| `AIDETECTOR_PRESETS_URL`       | Where newer presets are published: `detector`, `identity` and `kind` under it are folder listings in GitHub's format. Empty switches following them off. |
| `IMAGEIO_FFMPEG_EXE`           | Another FFmpeg than the one that comes with the detector, for both programs.                                                                             |
| `HOST`, `PORT`, `OPEN_BROWSER` | Listening address and port, and whether a browser opens. `HOST=127.0.0.1` also turns network discovery off.                                              |
| `ORIGIN`                       | The public address behind an HTTPS reverse proxy, such as `https://detector.example.com`. Set it behind any proxy.                                       |

A missing settings file starts an empty setup.

### Executables and Docker

`AI_DETECTOR_WEB_TARGET` set to `windows-x64-baseline`, `darwin-arm64` or `linux-x64-baseline` makes `pnpm build` compile a single executable. The complete application is assembled and tested by [`distribution/build.py`](../distribution/README.md).

The container image is built from the [`Dockerfile`](../Dockerfile) in the repository root and holds this server together with the detector it starts:

```sh
docker build -t ai-detector .
```

It serves port 3000 unless `PORT` says otherwise, and reads `/data`. `pnpm start` runs the same server without a container.

## Quality commands

`pnpm quality` checks the generated schema declarations, formatting, ESLint, translation catalogs, types, dependency rules and unit tests. Functions have a complexity ceiling of 15 and a nesting ceiling of 4; treat a hit as a prompt to look, not as a reason to split a coherent function. `pnpm build` and `pnpm test:production` check the real server; CI runs all three.

`.dependency-cruiser.cjs` rejects cycles, server code that imports components, browser code that imports server code or Node modules, remote handlers that call each other, shared models that depend on anything else, and unresolved imports.

### Appearance and the shadcn components

`routes/layout.css` holds the theme. The components in `lib/components/ui` are the published shadcn-svelte files and are not restyled or extended, so `pnpm shadcn` can replace them. Application variants live beside the feature components: `pill.svelte`, `filter-chips.svelte`, `link-rows.svelte`, `page-header.svelte`, `confirm-remove.svelte`.

### Languages

The interface is written in English in the source and translated at build time by [Wuchale](https://wuchale.dev). `wuchale.config.js` lists the languages from `lib/locales.ts`, the Vite plugin replaces text with catalog lookups, and `src/locales/<language>.po` holds the translations. Nothing is wrapped in a translate call. The `.po` files and the four loaders are sources; `src/locales/.wuchale/`, `data.js` and `plural.js` are generated and ignored by Git.

An installation has one language, `language` in `config.json`, taken from the first browser that saves settings and changed with the language menu. Until one is saved, each request is answered in the best match for its `Accept-Language`. `hooks.server.ts` runs every request inside `runInLanguage`; work that no request started, such as a Telegram review reply, uses the installation's language. Wuchale's own server loader returns empty text outside a request, which is why the loaders are custom.

Rules that keep text translatable:

- In `.ts` files, text outside a function is not translated. Return it from a function, as `navigation.ts` does, and give Valibot a message function: `v.minLength(1, () => 'Enter a name.')`.
- Write whole sentences. Do not join fragments or add an `s`: use `plural(count, ['# camera', '# cameras'])` from `lib/format.ts`. Text that starts in lower case is skipped by the extractor.
- Dates and numbers go through `lib/format.ts`.
- Thrown messages are shown to people, so `throw` statements are extracted too. Log lines, header names and file names are excluded; mark anything else that must stay as written with `/* @wc-ignore */`.
- Compare codes (`tone`, `stage`, `phase`), never translated text.

After changing text run `pnpm i18n` and fill the new empty `msgstr` entries in each `.po` file, using the terms in [`src/locales/README.md`](src/locales/README.md). `pnpm quality` fails while a catalog is incomplete or out of date. Automatic translation is off (`ai: null`), so nothing is sent to a service. Not translated: log lines, apart from a status or error message they quote, which keeps the language it was shown in; the JSON editor's schema descriptions; and the native launcher's menus.
