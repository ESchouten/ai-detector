# Application installers and updates

One download holds the whole application: the desktop app with the Java runtime it needs, the frozen detector, which is also its server, the app for browsers, and FFmpeg. People open **AI Detector** and set it up in its window.

## Installation and data

The [user guide](../README.md#install) lists the supported systems and the download for each. What each one sets up:

- **macOS**: `AI Detector.app`, dragged from the disk image to Applications.
- **Windows**: the program for the current user, in `%LOCALAPPDATA%\AIDetector\current`, with shortcuts on the desktop and in the Start menu.
- **Ubuntu**: a package with the program under `/opt/ai-detector`, an entry among the applications and one that opens it at sign-in. It also adds our apt index to the system, for updates. A preview does not, and is replaced by hand: Ubuntu would put the last release in its place, which has a higher number. An update closes the app, and opens it again for whoever is signed in and had it watching.

The app opens at sign-in, under that user's account, with its window hidden: by a LaunchAgent on macOS, the registry's Run key on Windows, and on Ubuntu an entry in `~/.config/autostart` that goes before the package's own in `/etc/xdg/autostart`. **Settings → Updates and starting up** turns it off. It is not a service that watches before anyone signs in. Where a desktop shows no icon beside the clock, as GNOME without an extension, the app goes on without one, and opening it again shows its window.

Releases are not notarized by Apple or signed with a Windows publisher certificate, so macOS may ask for approval in Privacy & Security, and Windows may show SmartScreen or block the installer under Smart App Control. The first download must therefore come from the official repository. Updates after that are checked with a key that is built into the installed copy; see [how updates are trusted](#how-updates-are-trusted).

Settings, models and recordings are in the [data folder](../README.md#good-to-know), outside the installed program, and updates and uninstallers leave them alone. On Linux that folder follows `$XDG_DATA_HOME`, and `AIDETECTOR_DATA_DIR` selects another folder on every system.

## Updates

[Velopack](https://docs.velopack.io/integrating/overview) installs and updates the app on Windows and the Mac. Its `vpk` tool is pinned in `dotnet-tools.json`, and the .NET SDK it runs on in `toolchain.json`.

One list per system, `releases.win.json` and `releases.osx.json` of the fixed GitHub release **app-update-channels**, offers the newest official release and the newest preview. The app reads it a minute after it starts and then every twelve hours, and says once in a notification when there is a newer version. That is installed under **Settings → Updates and starting up**, never silently: the app downloads the whole package, checks its size and SHA-256 by the signed list, stops the server, which lets the detector finish, and hands the package to Velopack's updater, which puts it in place and starts the new version. When a download or a check fails, the running version stays as it is. **Previews too** also offers previews; it starts on for an installed preview and off for an official release. Turned off, a computer on a preview waits for the next official release: an update never goes back.

Packages are always whole. Velopack makes no deltas here, so what is installed is exactly what the signed list vouches for.

Ubuntu updates the package with the system's other software, from the signed apt index on the latest official release. The app quits before its files are replaced, and opens again for whoever is signed in and had it watching. A preview there is replaced by the next official release.

### From versions 1.0 and 2.0

- **Windows**: they read the same `releases.win.json`, signed the same way, and install the new version as their next update.
- **Mac**: they update with Sparkle, so every Mac release also adds its disk image to `appcast.xml`, signed with the same key. Sparkle requires that the app in it carries that key (`SUPublicEDKey`) and the build version (`CFBundleVersion`). The new app then updates with Velopack.

## How updates are trusted

One Ed25519 key pair vouches for updates on both systems. Every installed app has the public key in `release.json`, among its resources.

`release_signatures.py` signs the exact bytes of a list, with `AI Detector Windows updates v1\n` or `AI Detector macOS updates v1\n` before them, so that a list for one system is none for the other. What is published is an envelope with the list and its signature, which therefore cannot get out of step. The app checks the signature before it reads the list, and the package before it is put in place. The Python and the Kotlin side both check the same [example](fixtures/signed-update.json). Programs for the Mac carry ad-hoc code signatures, which seal them without naming a publisher.

An unsigned list, another key or a changed package is refused. This stops anyone without the private key from bringing in an update. It does not stop a host from hiding updates or showing an older signed list, and it does not replace the operating system's trust in a publisher. Whoever controls the signing key or the release workflow controls updates.

## The desktop program

The app is the program people open; [the app's architecture](../app/ARCHITECTURE.md) describes how it starts and watches the server, keeps one copy running, opens at sign-in and keeps the computer awake. `--background` starts it with its window hidden, and `--quit` asks a running copy to stop watching and quit. The frozen detector lies among the app's resources, just as PyInstaller made it: Gradle would lose the links and permissions in it, so `build.py` puts it there afterwards.

## Port 80 on Linux

The server takes port 80 when it may, else 8070 or the next free one up to 8079, which stays clear of 8099 and 8080, where Agrigate can be. On Ubuntu a program needs root or a file capability for port 80, and a file capability would make Linux ignore the relative library paths the frozen detector loads its libraries by, so the Ubuntu package grants none: there it uses 8070. Versions 1.0 and 2.0 granted the capability to their web server, which was another program.

## Windows NVIDIA runtime

The Windows installer carries no GPU binaries. When automatic inference finds an NVIDIA device with compute capability 7.5 or newer, the server downloads a CUDA environment into the data folder and runs the same detector source in it. That environment uses CUDA 13.2, which needs driver branch 580 or newer. With an older driver the bundled Windows ML build detects, and the app asks to update the driver. An explicit ONNX provider and a configuration without a YOLO model bypass the download; a computer without such a device uses the bundled Windows ML build.

- The build stages `detector/nvidia-runtime/`: the detector source, an entry script, uv, a `runtime.json` naming the Python version, and two locks exported from the detector's lockfile: `pylock.cuda.toml` from the `nvidia` extra and `pylock.tensorrt.toml` from the optional TensorRT group. Every package is pinned by URL and SHA-256.
- uv installs Python and the packages under `runtimes/nvidia/<hash>/`, with its cache in `cache/uv/`. The hash covers the Python version and the lock, not the application version, so an application update reuses the environment and runs its own newer detector source in it. An update with other packages gets an environment of its own; once that is ready, the earlier one is removed, and from the cache the packages only it used.
- A GPU check must pass before `ready.json` marks the environment complete, and runs again at every launch. An interrupted download is retried; a failure stays visible and never silently falls back to the CPU. Pause and quit stop a running preparation.
- On compute capability 8.0 and newer, TensorRT is installed after the CUDA check, while monitoring already runs on CUDA, and monitoring restarts once when it is there. If that fails, CUDA stays in use and the attempt is deferred for 24 hours. Engines are built on the user's GPU by the detector (see [inference backends](../detector/ARCHITECTURE.md#inference-backends)) and are never shipped.

`test_nvidia_runtime.py` checks the staged payload and resolves every lock without downloading GPU binaries. CI installs the real packages on a Windows runner; it has no GPU, so GPU speed and model accuracy still need an NVIDIA machine with representative footage.

## Code map

| What | Where |
| --- | --- |
| The build: freezing the detector, the app around it | `build.py` |
| The downloads: Velopack for Windows and the Mac, the disk image, the Ubuntu package | `installers.py`, `macos/`, `linux/` (the package's own files, as they are in it) |
| The lists of updates and their signatures | `updates.py`, `release_signatures.py`, `macos/sparkle.sh` |
| What a tag is released as | `release_config.py` |
| Trying a build | `smoke.py` |
| The Windows NVIDIA runtime | `nvidia_runtime.py`, `nvidia/` |
| Reusing a frozen detector in CI | `tested_detector.py` |
| Public test keys, and stand-ins for other programs | `fixtures/` |

## Local builds and tests

Install uv and a JDK 21 (on a Mac not Homebrew's, which Compose refuses to package). Python is pinned in [`detector/.python-version`](../detector/.python-version). For Windows and the Mac also install the .NET SDK in `toolchain.json`, and Velopack's tool with `dotnet tool restore --tool-manifest distribution/dotnet-tools.json`.

One command builds the download for the computer it runs on, in `application-dist/`:

```sh
uv run --project detector --extra default --extra server --with-requirements distribution/requirements.txt python distribution/build.py all
```

On Windows, take `--extra windowsml` instead of `--extra default`. Freezing the detector takes most of the time: `--detector PATH` takes one that was frozen before, from `detector/dist/`. The version is `0.0.0` and it looks for no updates. `python distribution/build.py all --help` lists what CI adds for a release. Build one at a time per checkout.

Nothing is installed by this. Once it is, or straight from the folder that Gradle made, this tries it with a data folder of its own: the app is served and can ask a camera, a picture becomes an event, and all of it stops.

```sh
python distribution/smoke.py "/opt/ai-detector/bin/AI Detector" --background
```

Install one inference extra at a time: `default`, `nvidia` or `windowsml`, always with `server`. On Linux, `default` takes Torch from PyTorch's CPU index, which keeps several gigabytes of unused CUDA libraries out of the download.

Fast checks:

```sh
uv run --project detector --extra default --extra server --with-requirements distribution/requirements.txt python -m pytest distribution -n logical
```

They use temporary folders and public test keys, and install nothing. Some need more and are skipped without it: the Ubuntu package `dpkg-deb` and `desktop-file-validate`, the Windows package the .NET SDK, and the NVIDIA installation Windows with `NVIDIA_RUNTIME_BUNDLE` set to a staged runtime. On a Mac with `SPARKLE_SDK` set to Sparkle's tools (`macos/sparkle.sh DIR`), those make the list for versions 1.0 and 2.0 instead of a stand-in.

What no check here establishes: an update from 2.0 or between two new versions on Windows and the Mac, opening at sign-in, and detection on real hardware.

Regenerate the artwork with `swift app/composeApp/icons/render-artwork.swift` and `python app/composeApp/icons/render-ico.py`. The first renders the Mac icon, the disk image's background and the icons of the browser, Android and iPhone apps from the SVGs beside it.

## GitHub Actions previews

Push a `test-*` tag at the commit to test, with a new name for each build:

```sh
git tag test-2026-09-25-1
git push origin test-2026-09-25-1
```

GitHub runs **Application download** from that commit. When every platform passes, the installers are on the resulting **prerelease**: a Windows ZIP holding the setup EXE, a Mac DMG and a Linux DEB. The `.nupkg` files beside them are for automatic updates, and the APK is the app for Android. The container image is published under the tag's name, and as the branch whose newest commit was tagged, such as `rework-stars`. The run can also be started by hand for a branch, which publishes to the same preview channel and that branch's image. Its release gets the tag `test-0.0.N`, where phones look for the Android app that goes with their server; they do not find that of a tag you named yourself.

Previews show version `0.0.N`, where `N` is the workflow's run number. Every release also has an internal build version `N.0.0` that orders builds across both channels, so a preview can follow an official release with a higher display version. Keep the workflow's file name and its run-number sequence.

A published build is never rebuilt. Retry a failed run; after a successful one, push a new tag.

Prefer a pushed tag when the branch changes workflow files. Creating the release tag from a manual run on such a branch needs a repository secret `RELEASE_TOKEN` with Contents and Workflows write permission, because GitHub's built-in token cannot be given the second.

[CI workflows](#ci-workflows) describes the jobs, their artifacts and how to debug a failure.

## Publishing a release

Push an increasing `vX.Y.Z` tag. A version with a build suffix is rejected.

A version with a prerelease suffix, such as `v1.0.0-rc.0`, is a release candidate. It is published on the preview channel under that name, which the release page and the app's settings show. Windows, macOS and Linux show its preview version `0.0.N`, by which updaters order it among the previews, so test builds pushed after it still reach its installations. Its installations receive the official release as any preview installation does; on Ubuntu by hand. Like any preview it keeps the presets it was built with. Its container image is published as `1.0.0-rc.0`, never as `latest`.

The workflow builds, installs and tries every download. The new release takes the place of the one before it in the signed list of its system, where the other channel's newest stays. When every system has succeeded, the release is published with its downloads, and after that the lists are, which installed apps read from the fixed release **app-update-channels**. Runs wait for each other, because every release changes the same lists. Never edit or delete a published version: the lists refer to its packages.

These entries under **Settings → Secrets and variables → Actions** are required:

- variable `SPARKLE_PUBLIC_KEY`: the base64 public Ed25519 key built into every installed app;
- secret `SPARKLE_PRIVATE_KEY`: the 32-byte seed, base64-encoded, as exported by Sparkle's `generate_keys -x`;
- secret `APT_SIGNING_KEY`: the armored private GPG key that signs the package list Ubuntu updates from, whose public half is in `linux/etc/apt/sources.list.d/ai-detector.sources`. When it is lost, replace both; Ubuntu installations then need one new package installed by hand;
- secrets `ANDROID_KEYSTORE`, base64-encoded, and `ANDROID_KEYSTORE_PASSWORD`: the key that signs the app for Android. A phone takes a new version only when the same key signed it, so when it is lost, everybody has to remove the app and install it again. Previews go without the app for Android until this key is there. Make it once and keep a copy:

  ```sh
  keytool -genkeypair -keystore ai-detector.keystore -alias ai-detector -keyalg RSA -keysize 4096 -validity 20000 -dname "CN=AI Detector"
  base64 < ai-detector.keystore | gh secret set ANDROID_KEYSTORE
  gh secret set ANDROID_KEYSTORE_PASSWORD
  ```

From 2027, country by country, Android refuses apps from outside a store whose maker has not registered its name, `com.eschouten.detector`, and the fingerprint of this key in the [Android Developer Console](https://developer.android.com/developer-verification).

The production Sparkle key is backed up in the maintainer's macOS login Keychain under account `io.github.eschouten.ai-detector`; `generate_keys --account io.github.eschouten.ai-detector -p` prints its public half. GitHub Secrets cannot be read back, so that Keychain entry is the backup. Never replace one half without the other: installed applications trust the public key they were built with. The public test keys in `fixtures/` must never sign a release.

Before the first release of the new app, try on a Mac and on Windows: an update from 2.0, and one between two new versions, while it watches; confirm that it goes on watching afterwards with the same settings, recordings and sign-in preference. Also try an update whose download was interrupted.

## CI workflows

| Workflow | Runs on | Does |
| --- | --- | --- |
| [Application download](../.github/workflows/application.yml) | `v*`, `test-*`, manual | Runs the checks below, builds each download around a tested detector, installs it and tries it, then publishes the signed release and the container image. |
| [Detector Tests](../.github/workflows/detector-tests.yml) | Relevant pull requests and pushes to `main`, manual, and every application build | Lint, formatting and types; tests, with branch coverage on Linux; schemas and the wheel. |
| [App tests](../.github/workflows/app-tests.yml) | The same | The app's tests; the browser, Android and iPhone builds on Linux. |
| [Desktop distribution tests](../.github/workflows/distribution-tests.yml) | The same | The build, the downloads, the lists of updates and their signatures. |
| [Container image](../.github/workflows/container-tests.yml) | Pull requests and pushes to `main` that change the `Dockerfile`, its ignore file or the dependency files it installs from, manual | Builds the image for amd64 and arm64 without publishing it, and tries it. |
| [End-to-end test](../.github/workflows/e2e-tests.yml) | Every pull request and push to `main`, manual | Sets up Cow Catcher over the app's API with the real server and detector, a camera that plays the example clip, and Telegram answered on the runner, until both recipients get the mounting. |
| [Workflow syntax](../.github/workflows/workflow-tests.yml) | Every distribution test run, also in an application build | Lints workflow files and the scripts in them. |

An application build runs the detector, app and distribution checks for the exact commit it releases. These start together: freezing the detector for each system, the checks, and a real installation of the Windows NVIDIA runtime. The download of a system waits only for its own detector. The release waits for all of it.

Freezing the detector is the slowest step, and its result depends only on the detector's sources and presets, its locked dependencies and the build scripts. A preview therefore first looks for an earlier application build of this repository that froze and tried the same, takes that build's detector, and writes its own reference into `aidetector/version.py`, which stays a plain file in the frozen detector for this. If there is none, or anything on that path fails, it freezes and tries one as usual. Official `v*` releases always freeze afresh. `tested_detector.py` accepts an earlier build only from this repository's own tag or manual runs, never from a pull request.

Artifacts of a run:

- `native-build-PLATFORM`: the tested detector, as a tar to keep permissions and links, for seven days, so that packaging can be tried again. A small `detector-PLATFORM-HASH` beside it says from what it was made.
- `AI-Detector-PLATFORM`: the download, and for Windows and the Mac the package by which installed apps update.
- `update-feeds-PLATFORM`: for Windows and the Mac, the signed lists with this release in them.

Every build also builds `ghcr.io/eschouten/ai-detector` for amd64 and arm64 on native runners, and publishes it only after both have been tried and the checks succeed: an official release as `X.Y.Z` and `latest`, a release candidate as `X.Y.Z-rc.N`, and a test build as `0.0.N` and under its tag. Every build moves `preview`, which follows both channels as **Previews too** does. Every build also moves the image of each branch whose newest commit it was built from, such as `rework-stars` or `main`. The image and the release do not wait for each other, but the next build waits for both.

Python is pinned in [`detector/.python-version`](../detector/.python-version); the other tool versions are in `toolchain.json`, `dotnet-tools.json`, the app's Gradle files and the lockfiles. The workflows call the same `build.py` as a local build, through these actions:

| Action | Does |
| --- | --- |
| [setup-detector](../.github/actions/setup-detector/action.yml) | uv, Python and the detector's locked dependencies |
| [setup-app](../.github/actions/setup-app/action.yml) | The JDK and Gradle |
| [setup-distribution](../.github/actions/setup-distribution/action.yml) | Python and uv, and .NET with Velopack's tool |
| [package-application](../.github/actions/package-application/action.yml) | Builds the download around the tested detector, installs it, tries it, and adds it to the lists of updates |
| [setup-container](../.github/actions/setup-container/action.yml) | Buildx and registry login |

To debug a failure, open the first failing step, not the jobs skipped after it; `gh run view RUN_ID --log-failed` prints its log. Diagnostics of a failure are kept for seven days. Run the same check locally: `actionlint` for the workflow files, and the [local checks](#local-builds-and-tests) for the rest.
