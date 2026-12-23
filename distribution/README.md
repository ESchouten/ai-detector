# Application installers and updates

One application release contains the desktop app, with the Java runtime it needs, the frozen detector, which is also its server, the app for browsers and FFmpeg. People open **AI Detector** and set it up in its window.

## Installation and data

The [user guide](../README.md#install) lists the supported systems and the download for each. What each installer sets up:

- **macOS**: `AI Detector.app`, dragged from the disk image to Applications, with a menu-bar icon.
- **Windows**: the program for the current user, in `%LOCALAPPDATA%\AIDetector\current`, with a tray icon and shortcuts on the desktop and in the Start menu.
- **Ubuntu**: the program under `/opt/ai-detector`, with an Applications entry and a sign-in entry.

The app opens at sign-in, under that user's account, with its window hidden: a LaunchAgent on macOS, the registry's Run key on Windows, an entry in `~/.config/autostart` that overrides the package's one in `/etc/xdg/autostart` on Ubuntu. **Settings → This computer** turns it off. It is not a service that monitors before anyone signs in.

Releases are not notarized by Apple or signed with a Windows publisher certificate, so macOS may ask for approval in Privacy & Security and Windows may show SmartScreen or block the installer under Smart App Control. The first download must therefore come from the official repository. Updates after that are verified against a key built into the installed copy; see [how updates are trusted](#how-updates-are-trusted).

Settings, models and recordings live in the [data folder](../README.md#good-to-know), outside the installed program, and updates and uninstallers leave them alone. On Linux that folder follows `$XDG_DATA_HOME`, and `AIDETECTOR_DATA_DIR` selects another folder on every system.

## Updates

[Velopack](https://docs.velopack.io/integrating/overview) installs and updates the Windows and Mac app; its `vpk` tool is pinned in `dotnet-tools.json`, and the .NET SDK it runs on in `toolchain.json`. Ubuntu updates the package from the release's signed apt index, with the system's other software.

The app reads the signed feed of the **app-update-channels** release, `releases.win.json` or `releases.osx.json`, a minute after it starts and then every twelve hours, and tells once in a notification when a newer version is there. It is installed under **Settings → This computer**, never silently: the app downloads the full package, checks its size and SHA-256 against the signed feed, stops the server, which drains the detector, and hands the package to Velopack's updater, which puts it in place and starts the new version. A failed download or check leaves the running version as it is. **Previews too** also offers preview builds; it starts on for a preview installation and off for an official one. Turned off, a computer on a preview waits for the next official release: an update never goes back.

Packages are always full: Velopack makes no deltas here, so what is installed is exactly what the signed feed vouches for.

### From version 1.0

- **Windows**: 1.0's launcher reads the same `releases.win.json`, signed the same way, and installs the new version as its next update.
- **Mac**: 1.0 updates with Sparkle, so every Mac release also publishes `appcast.xml` with one item: the new disk image, signed with the same key, whose app carries that key (`SUPublicEDKey`) and the build version as `CFBundleVersion`, as Sparkle requires. The new app then updates with Velopack.

## How updates are trusted

Both platforms use one Ed25519 key pair. The public key is built into every installed application, in `release.json` beside the app.

`release_signatures.py` signs the exact bytes of each feed, prefixed with `AI Detector Windows updates v1\n` or `AI Detector macOS updates v1\n`. The published feed is an envelope holding that payload and its signature together, so they cannot be published out of step. The app verifies the signature before it reads the feed, and checks the package against the signed size and hash before it is applied. A shared [fixture](fixtures/signed-update.json) is checked by both the Python and the Kotlin side. Payloads on the Mac carry ad-hoc code signatures, which satisfy local integrity checks without naming a publisher.

An unsigned feed, a wrong key or a changed package is refused; there is no unsigned fallback. This stops anyone without the private key from introducing an update. It does not stop a host from hiding updates or replaying an older signed feed, and it does not replace the operating system's publisher trust. Whoever controls the signing key or the release workflow controls updates.

## The desktop program

The app is the program people open; [the app's architecture](../app/ARCHITECTURE.md#the-desktop-program) describes how it starts and watches the server, keeps one copy running, opens at sign-in and keeps the computer awake. `--background` starts it with its window hidden, and `--quit` asks a running copy to stop monitoring and quit. The frozen detector lies among the app's resources, under `resources/detector`.

## Port 80 on Linux

The server takes port 80 when it may, else 8070 or the next free one up to 8079, which stays clear of Agrigate's 8080 and 8099. On Ubuntu a program needs root or a file capability for port 80, and a file capability would make Linux ignore the relative library paths the frozen detector loads its libraries by, so the Ubuntu package grants none: there it uses 8070. Version 1.0 granted the capability to its web server, which was another program.

## Windows NVIDIA runtime

The Windows installer carries no GPU binaries. When automatic inference finds an NVIDIA device with compute capability 7.5 or newer, the server downloads a CUDA environment into the data folder and runs the same detector source in it. That environment uses CUDA 13.2, which needs driver branch 580 or newer. With an older driver starting stops with a request to update it, and does not fall back to Windows ML: every supported card has a newer driver. An explicit ONNX provider and a configuration without a YOLO model bypass the download; a computer without such a device uses the bundled Windows ML build.

- The build stages `detector/nvidia-runtime/`: the detector source, an entry script, uv, a `runtime.json` naming the Python version, and two locks exported from the detector's lockfile: `pylock.cuda.toml` from the `nvidia` extra and `pylock.tensorrt.toml` from the optional TensorRT group. Every package is pinned by URL and SHA-256.
- uv installs Python and the packages under `runtimes/nvidia/<hash>/`, with its cache in `cache/uv/`. The hash covers the Python version and the lock, not the application version, so an application update reuses the environment and runs its own newer detector source in it. An update with other packages gets an environment of its own; once that is ready, the earlier one is removed, and from the cache the packages only it used.
- A GPU check must pass before `ready.json` marks the environment complete, and runs again at every launch. An interrupted download is retried; a failure stays visible and never silently falls back to the CPU. Pause and quit stop a running preparation.
- On compute capability 8.0 and newer, TensorRT is installed after the CUDA check. If that fails, CUDA stays in use and the attempt is deferred for 24 hours. Engines are built on the user's GPU by the detector (see [inference backends](../detector/ARCHITECTURE.md#inference-backends)) and are never shipped.

`test_nvidia_runtime.py` checks the staged payload and resolves every lock without downloading GPU binaries. CI installs the real packages on a Windows runner; it has no GPU, so GPU speed and model accuracy still need an NVIDIA machine with representative footage.

## Code map

| Change | Owner |
| --- | --- |
| Build stages | `build.py`; CI calls the same commands |
| Installers: Velopack for Windows and Mac, the disk image, the Ubuntu package | `installers.py`, `linux/`, `macos/` |
| Update feeds and signatures, the feed for 1.0's Macs | `updates.py`, `update_channels.py`, `release_signatures.py`, `macos/sparkle.sh` |
| Ad-hoc signatures on the Mac | `sign_macos.py` |
| Setup, detection and shutdown of a build | `smoke.py` |
| The Windows NVIDIA runtime | `nvidia_runtime.py`, `nvidia/` |
| Reusing a frozen detector in CI | `tested_detector.py` |
| Public test data | `fixtures/` |

## Local builds and tests

Install uv and a JDK 21; Python is pinned in [`detector/.python-version`](../detector/.python-version). Windows and Mac installers need the .NET SDK in `toolchain.json` (`dotnet tool restore --tool-manifest distribution/dotnet-tools.json`); Ubuntu packages need `desktop-file-validate` and `dpkg-deb`.

One command builds a complete preview for the computer it runs on, checks setup, detection and graceful shutdown, and creates the installer:

```sh
uv run --project detector --extra default --extra server --with-requirements distribution/requirements.txt python distribution/build.py all
```

It checks the host, the tools and the output folder before compiling. Previews have version `0.0.0` and updates disabled, and the command never installs the result. Use `--output` for another empty folder and `--detector PATH` to reuse an already frozen detector. Run one build at a time per checkout.

CI runs `build.py detector`, then `build.py all --detector PATH`. `build.py app --detector PATH` builds only the desktop app around a detector. `--version` is the numeric application version, `--build-version` the build version `N.0.0`, `--update-feed` where the signed feeds are, `--ref` the Git reference the programs report, and `--channel preview` makes a test build that keeps the presets it was built with. `build.py stamp-detector FOLDER --ref REF` writes a new reference into an already frozen detector, which CI uses to skip freezing when the detector's sources did not change.

Install one inference extra at a time: `default`, `nvidia` or `windowsml`, always with `server`. On Linux, `default` takes Torch from PyTorch's CPU index, which keeps several gigabytes of unused CUDA libraries out of the installer. Linux packages are compressed with Zstandard level 9, which gives a slightly larger download for a much shorter build.

Fast checks:

```sh
uv run --project detector --extra default --extra server --with-requirements distribution/requirements.txt python -m unittest discover -s distribution -p 'test_*.py'
```

Some tests need more and are skipped without it: the Velopack package test needs Windows with the .NET SDK, the feed for 1.0's Macs a Mac with `SPARKLE_SDK` set to Sparkle's tools (`macos/sparkle.sh DIR`), and the NVIDIA installation test Windows with `NVIDIA_RUNTIME_BUNDLE` set to a staged runtime. They use temporary data and public test keys and never install anything.

What no test here establishes: installing a downloaded application on a clean machine, an update from 1.0 or between two new versions, sign-in startup, and inference on real hardware.

Regenerate the artwork with `swift app/composeApp/icons/render-artwork.swift` and `python app/composeApp/icons/render-ico.py`. The first renders the Mac icon, the disk image's background and the icons of the browser, Android and iPhone apps from the SVGs beside it.

## GitHub Actions previews

Push a `test-*` tag at the commit to test, with a new name for each build:

```sh
git tag test-2026-09-25-1
git push origin test-2026-09-25-1
```

GitHub runs **Application download** from that commit. When every platform passes, the installers are on the resulting **prerelease**: a Windows ZIP holding the setup EXE, a Mac DMG and a Linux DEB. The `.nupkg` files beside them are for automatic updates. The container image is published under the tag's name, and as the branch whose newest commit was tagged, such as `rework-stars`. The run can also be started by hand for a branch, which publishes to the same preview channel and that branch's image.

Previews show version `0.0.N`, where `N` is the workflow's run number. Every release also has an internal build version `N.0.0` that orders builds across both channels, so a preview can follow an official release with a higher display version. Keep the workflow's file name and its run-number sequence.

A published build is never rebuilt. Retry a failed run; after a successful one, push a new tag.

Prefer a pushed tag when the branch changes workflow files. Creating the release tag from a manual run on such a branch needs a repository secret `RELEASE_TOKEN` with Contents and Workflows write permission, because GitHub's built-in token cannot be given the second.

[CI workflows](#ci-workflows) describes the jobs, their artifacts and how to debug a failure.

## Publishing a release

Push an increasing `vX.Y.Z` tag. A version with a build suffix is rejected.

A version with a prerelease suffix, such as `v1.0.0-rc.0`, is a release candidate. It is published on the preview channel under that name, which the release page and the app's settings show. Windows, macOS and Linux show its preview version `0.0.N`, by which updaters order it among the previews, so test builds pushed after it still reach its installations. Its installations receive the official release as any preview installation does. Like any preview it keeps the presets it was built with. Its container image is published as `1.0.0-rc.0`, never as `latest`.

The workflow reads the signed history of the channel, builds the Windows and Mac packages, and combines both channels into one newly signed feed per system. When every platform has succeeded it publishes the versioned release and promotes the feeds to the fixed **app-update-channels** release, which installed apps read; **app-updates** and **app-preview-updates** hold each channel's own history, from which the combined feeds are built. Release runs are serialized because both channels write the same feeds. Never edit or delete a published version: the feeds refer to its packages.

Two entries under **Settings → Secrets and variables → Actions** are required:

- variable `SPARKLE_PUBLIC_KEY`: the base64 public Ed25519 key built into every installed app;
- secret `SPARKLE_PRIVATE_KEY`: the 32-byte seed, base64-encoded, as exported by Sparkle's `generate_keys -x`.

The production key is backed up in the maintainer's macOS login Keychain under account `io.github.eschouten.ai-detector`; `generate_keys --account io.github.eschouten.ai-detector -p` prints its public half. GitHub Secrets cannot be read back, so that Keychain entry is the backup. Never replace one half without the other: installed applications trust the public key they were built with. The public test keys in `fixtures/` must never sign a release.

Before the first release of the new app, try on a Mac and on Windows: an update from 1.0, and one between two new versions, with monitoring running while it downloads; confirm that monitoring resumes with the same settings, recordings and sign-in preference. Also try an update whose download was interrupted.

## CI workflows

| Workflow | Runs on | Does |
| --- | --- | --- |
| [Application download](../.github/workflows/application.yml) | `v*`, `test-*`, manual | Checks all three systems, builds the desktop app around a tested detector on each, then publishes signed official or preview updates and the container image. |
| [Detector Tests](../.github/workflows/detector-tests.yml) | Relevant pull requests and pushes to `main`, manual, and every application build | Lint, formatting and types; tests on three systems, with branch coverage on Linux; schemas and the wheel. |
| [App tests](../.github/workflows/app-tests.yml) | The same | The app's tests on Linux and Windows; the browser, Android and iPhone builds on Linux. |
| [Desktop distribution tests](../.github/workflows/distribution-tests.yml) | Relevant pull requests and pushes to `main`, manual, and every application build | Build stages, installers, update feeds and their signatures. |
| [Container image](../.github/workflows/container-tests.yml) | Pull requests and pushes to `main` that change the `Dockerfile`, its ignore file or the dependency files it installs from, manual | Builds the image for amd64 and arm64 without publishing it and runs the container smoke check. |
| [End-to-end test](../.github/workflows/e2e-tests.yml) | Every pull request and push to `main`, manual | Sets up Cow Catcher over the app's API with the real server and detector, a camera that plays the example clip, and Telegram answered on the runner, until both recipients get the mounting. |
| [Workflow syntax](../.github/workflows/workflow-tests.yml) | Every distribution test run, also in an application build | Lints workflow files and their embedded scripts. |

An application build runs the detector, app and distribution checks for the exact commit it releases. After the release configuration, these start together: freezing the detector per system, those checks, and a real installation of the Windows NVIDIA runtime. Each installer job waits only for its own system's detector, builds the app around it, smoke-tests the result and makes the installer and feeds. Publication needs every installer and check to succeed. Runs are serialized across official and preview releases because both write the same update feeds.

Freezing the detector is the slowest step, and its result depends only on the detector's sources, its locked dependencies and the build scripts. A preview build therefore first looks for an earlier application build of this repository that froze and smoke-tested the same inputs, takes that build's binaries, and writes its own reference into `aidetector/version.py`, which the freeze keeps as a plain file for this purpose. If none is found, or anything on that path fails, it freezes and smoke-tests as usual. Official `v*` releases always freeze afresh. Editing `application.yml`, `build.py` or the PyInstaller hooks changes those inputs, so the next build freezes again. `tested_detector.py` accepts an earlier build only from this repository's own tag or manual runs, never from a pull request.

Artifacts of a run:

- `native-build-PLATFORM`: the tested detector, as a tar to keep executable permissions and macOS symlinks, kept seven days so a packaging retry can reuse them. A small `detector-PLATFORM-HASH` marker beside it names the detector inputs it contains.
- `AI-Detector-PLATFORM`: one installer each, a Mac `.dmg`, a Windows setup `.exe` or a Linux `.deb`.
- `update-files-PLATFORM` (Mac and Windows): update packages and signed feeds, and on the Mac the feed for 1.0, for the publishing job.

Every build also builds `ghcr.io/eschouten/ai-detector` for amd64 and arm64 on native runners, and publishes it only after both architectures pass the container smoke check and the detector, app, distribution and workflow checks succeed: an official release as `X.Y.Z` and `latest`, a release candidate as `X.Y.Z-rc.N`, and a test build as `0.0.N` and under its tag. Every build moves `preview`, which follows both channels as **Previews too** does. Every build also moves the image of each branch whose newest commit it was built from, such as `rework-stars` or `main`. The image and the desktop release do not wait for each other, but the next build waits for both.

Python is pinned in [`detector/.python-version`](../detector/.python-version); the other tool versions are in `toolchain.json`, `dotnet-tools.json`, the app's Gradle files and the lockfiles. The workflows call the same `build.py` stages as a local build, through these actions:

| Action | Does |
| --- | --- |
| [setup-detector](../.github/actions/setup-detector/action.yml) | uv, Python and the detector's locked dependencies |
| [setup-app](../.github/actions/setup-app/action.yml) | The JDK and Gradle |
| [setup-distribution](../.github/actions/setup-distribution/action.yml) | Python and uv, and on Windows and Mac .NET with Velopack's tool |
| [package-application](../.github/actions/package-application/action.yml) | Builds the app around the tested detector, smoke-tests it, creates the installer and update feeds |
| [setup-container](../.github/actions/setup-container/action.yml) | Buildx and registry login |

To debug a failure, open the first failing step, not the jobs skipped after it; `gh run view RUN_ID --log-failed` prints its log. Failure diagnostics are kept for seven days. Run the matching check locally: `actionlint` for the workflow files, and the [local checks](#local-builds-and-tests) for the rest.
