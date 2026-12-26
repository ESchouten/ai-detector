# Working on AI Detector

The repository has three deployable responsibilities. The detector owns inference and event rules, and its server (`aidetector --serve`) the settings, the detector's process and the API; the app owns what people see, on the computer, in browsers and on phones; distribution assembles them into one download.

| Start here | Responsibility | Checks |
| --- | --- | --- |
| [App architecture](app/ARCHITECTURE.md) | The app for the computer, browsers, Android and iPhone; the program that people install | `cd app && ./gradlew :composeApp:jvmTest` |
| [Detector reading path](detector/README.md) | Sources, models, events, validation and delivery; the server | The [development checks](detector/README.md#development-checks) in its README |
| [Distribution](distribution/README.md) | Installers, updates, and trying a release out | The [fast checks](distribution/README.md#local-builds-and-tests) in its README |

## How the parts connect

```mermaid
flowchart TB
    User["Farmer: the app on the computer, in a browser or on a phone"]
    Sources["Cameras and video files"]

    subgraph Installation["Installation on a PC or Jetson"]
        Server["Server · aidetector --serve<br/>Settings, presets, live pictures, recordings, devices"]
        Config[("config.json")]
        App[("app.json")]
        Detector["Detector · aidetector --managed"]
        Archive[("detections/<br/>Metadata, pictures and video")]

        Server <-->|settings| Config
        Server <-->|notes about this computer| App
        Config -->|read at start| Detector
        Detector -->|recordings| Archive
        Archive -->|recordings and reviews| Server
        Server -.->|starts and stops, who is where| Detector
        Detector -.->|status, live pictures and boxes| Server
    end

    User <-->|HTTP API and live socket| Server
    Sources -->|pictures| Detector
    Sources -->|camera checks| Server
    Detector <-->|optional AI check| VLM["AI provider"]
    Detector -->|alerts| Telegram["Telegram"]
    Detector -->|alerts| Webhooks["Webhooks"]
    Server <-->|connecting chats, review buttons| Telegram
    Server -->|test alarm, outage notices| Ntfy["ntfy"]
    Server -->|newer presets, daily| GitHub["Presets on GitHub"]
    Farm["Outside system, such as Agrigate"] -->|who is where| Server
```

The dotted arrows are the managed process: the server starts the detector, and the two talk over its [output and input](detector/ARCHITECTURE.md#the-connection-with-the-server). The server loads no models, so a crash in inference never takes the app down. `config.json`, the folders `detections/` and `individuals/` and those messages are the contract between the two. On a desktop the app starts the server and starts it again when it stops; in Docker the container runs the server. Model downloads and health checks are left out. Update the diagram when a process boundary or one of these exchanges changes.

The detector also [runs by itself](detector/README.md#run-it) on a `config.json` written by hand.

## Local setup

Use uv and a JDK 21. `distribution/toolchain.json` pins the .NET SDK that Velopack needs on Windows and macOS. Python 3.12 is the minimum supported version; uv selects the exact development and build version from [`detector/.python-version`](detector/.python-version). CI and the downloadable Windows CUDA runtime use the same pin. From the repository root:

```sh
uv sync --project detector --locked --extra default --extra server
```

Then run the checks in the table at the top for the part you changed. Tests use temporary files and generated media; they do not need farm cameras or notification credentials.

Run the server with a disposable data folder, and the desktop app or a browser against it:

```sh
cd detector && uv run --no-sync aidetector --serve --port 8070 --data-dir /tmp/ai-detector-development
cd app && AIDETECTOR_SERVER=../detector/.venv/bin/aidetector AIDETECTOR_DATA_DIR=/tmp/ai-detector-development ./gradlew :composeApp:run
```

The desktop app starts a server by itself, and uses the one of the first line when that runs for the same data folder. Once `./gradlew :composeApp:wasmJsBrowserDistribution` built the app for browsers, the server of the checkout has it at its address. [The end-to-end test](detector/tests/e2e/) sets up Cow Catcher over the API with the real detector, a camera played by [mediamtx](https://github.com/bluenviron/mediamtx) and Telegram answered on this computer: put mediamtx on the `PATH` and run `uv run --no-sync pytest tests/e2e` in `detector/`.

Never use real notification destinations in automated tests.

To build a complete desktop preview with the same stages used in CI, follow the [single-command build](distribution/README.md#local-builds-and-tests).

## Repository map

| Location | Owns |
| --- | --- |
| `detector/` | Python application, runtime dependencies, tests and architecture contracts |
| `app/` | The Compose app, for the computer, browsers, Android and iPhone, and its tests |
| `config/` | Presets, the generated schemas and configuration guidance |
| `distribution/` | Building, installing and updating what people download, the tools for that and their tests |
| `ruff.toml` | Shared Python formatting, import and complexity rules |
| `AGENTS.md`, `evals/` | What coding agents must know to work here, and the [small tasks](evals/README.md) that test it |
| `.github/` | CI orchestration using those same build stages and quality tools |
| `.vscode/` | Editor settings and recommended extensions |

Python tools discover the root `ruff.toml` from either the repository or component directory. Do not copy its rules into another project file. The [configuration guide](config/README.md) identifies each settings file's owner; the [distribution guide](distribution/README.md) identifies build outputs and tool versions.

## Keeping packages current

[Dependabot](.github/dependabot.yml) opens one pull request every Monday with the minor and patch updates of the app's Gradle libraries, the release tools and the GitHub Actions, and one for the detector's lock file. Merge them when the checks pass. Updates of PyTorch, ONNX Runtime, Ultralytics or OpenCV also need a look on real hardware, as the last paragraph of this guide says: CI has no graphics card.

Major versions are not proposed. List them with `uv lock --project detector --upgrade --dry-run`, and in `app/` for the Kotlin, Compose and Ktor versions in the Gradle files, and take them one at a time. These wait for something else:

| Package | Stays at | Until |
| --- | --- | --- |
| TensorRT on Windows with NVIDIA | The version pinned in `detector/pyproject.toml` | Someone checks a newer one on an NVIDIA computer |
| NumPy | 2.3, the last that coremltools 9 converts models with on a Mac; other platforms keep the same version | coremltools converts with NumPy 2.4 |
| Ultralytics | 8.4.243, the last with the tracker names were measured with | A newer tracker keeps cows apart as well in a full barn |
| OpenCV | 5.0, which enlarges pictures more exactly than 5.1 on ARM processors | Names on a recorded barn are as good with a newer one |
| Container base images in the `Dockerfile` | Their pinned digests | Someone qualifies a newer one, as the comments there say |

An update of Ultralytics deserves a comparison of detections and tracks before and after on recorded pictures: a release can change how its tracker follows, which head of a model it runs by default, how a prepared backend is reused or how models are downloaded, without any test failing.

## Changing a feature

Follow one request through the relevant feature before adding files: the [app architecture](app/ARCHITECTURE.md), the [server](detector/src/aidetector/server/) and the [detector reading path](detector/README.md#working-on-it) show the route. Keep new behavior with its existing owner; create a module when it isolates a real responsibility, not to match a diagram.

The Python-generated schemas in `config/` are shared contracts. After changing Python configuration, the contract between the server and the detector or the server's API, regenerate them as the [configuration guide](config/README.md#who-owns-which-file) describes; the app's [test of the API](app/ARCHITECTURE.md#tests) then says which of its types must follow.

The app is translated (English, Dutch, German, French, Spanish, Italian, Portuguese, Polish, Russian, Ukrainian, Turkish, Chinese). Write text in sentences a farmer would understand, in the code as `t("English")`, and add it to every file in `app/composeApp/src/commonMain/composeResources/files/texts/`; [Texts](app/ARCHITECTURE.md#texts) says how, and what the test checks. The server's own few texts, such as those on Telegram, are in `detector/src/aidetector/server/texts.json`.

Before handing off a change, state what behavior changed, which tests establish it, and what still requires a target machine. A passing CPU smoke test does not establish GPU acceleration, live camera behavior or signed installer support.
