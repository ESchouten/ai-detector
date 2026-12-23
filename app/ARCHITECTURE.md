# App architecture

One Kotlin Multiplatform project with one Compose UI, for the desktop, browsers (wasm), Android and iPhone. The app holds no state of its own beyond a phone's paired address: everything it shows and changes goes through the server's API (`aidetector --serve`, [detector/src/aidetector/server](../detector/src/aidetector/server/)), under `/api/v1`, and its live socket.

## Modules

| Module | What it is |
| --- | --- |
| [`shared`](shared/) | The API: [`Api`](shared/src/commonMain/kotlin/com/eschouten/aidetector/api/Api.kt) (one call per endpoint, each answers or throws an `ApiProblem`), the types in [`Models.kt`](shared/src/commonMain/kotlin/com/eschouten/aidetector/api/Models.kt), and [`Session`](shared/src/commonMain/kotlin/com/eschouten/aidetector/app/Session.kt), what every screen reads: settings, cameras, monitoring, access, kept up to date from the live socket. Ktor with one engine per platform (`Http.*.kt`). |
| [`composeApp`](composeApp/) | The UI in `commonMain`, one file per part (`Setup`, `Live`, `Recordings`, `Identities`, `Settings`, `Alerts`, …), [`Shell.kt`](composeApp/src/commonMain/kotlin/com/eschouten/aidetector/ui/Shell.kt) for the tabs and routes, and [`Platform`](composeApp/src/commonMain/kotlin/com/eschouten/aidetector/ui/Platform.kt), the little that differs per platform: where the server is, links, files. `jvmMain` is the desktop program, `wasmJsMain` the page the server serves, `iosMain` the iPhone's entry. |
| [`androidApp`](androidApp/) | The Android Activity around the UI. Only included when an Android SDK is present (`ANDROID_HOME`). |
| [`iosApp`](iosApp/) | The SwiftUI window around the UI; `xcodegen` makes the Xcode project from `project.yml`. |

## The desktop program

[`Main.kt`](composeApp/src/jvmMain/kotlin/com/eschouten/aidetector/ui/Main.kt) is the program the installers put on Windows, macOS and Ubuntu. The frozen detector lies among its resources (`resources/detector`), and is also the server:

- [`LocalServer`](composeApp/src/jvmMain/kotlin/com/eschouten/aidetector/ui/LocalServer.kt) runs `aidetector --serve --attached` and starts it again after a stop, waiting longer each time (up to 30 s). A server already running for the same data folder (`server.json`) is used instead. On quit it writes `quit` on the server's input and waits for monitoring to stop.
- [`SingleInstance`](composeApp/src/jvmMain/kotlin/com/eschouten/aidetector/ui/SingleInstance.kt) lets a second start show the first one's window, or quit it (`--quit`, which the Ubuntu package's menu and removal use).
- [`SignIn`](composeApp/src/jvmMain/kotlin/com/eschouten/aidetector/ui/SignIn.kt) opens it at sign-in, with `--background`: the registry's Run key on Windows, a LaunchAgent on macOS, an autostart entry on Ubuntu.
- [`Awake`](composeApp/src/jvmMain/kotlin/com/eschouten/aidetector/ui/Awake.kt) keeps the computer from sleeping by itself while monitoring is on.
- [`DesktopUpdates`](composeApp/src/jvmMain/kotlin/com/eschouten/aidetector/ui/DesktopUpdates.kt) reads the signed Velopack feed (`release.json` says where, and with which key), chooses the newest version allowed, checks the package's size and SHA-256, and hands it to Velopack's updater. The signature format is [distribution/release_signatures.py](../distribution/release_signatures.py)'s, which a shared fixture checks from both sides.

`AIDETECTOR_SERVER` runs another server program instead of the bundled one, such as the checkout's `detector/.venv/bin/aidetector`.

## Words

The English text is in the code: `w("alerts.quiet", "Quiet hours")`, with `{name}` for values and `w.count(...)` for plurals. The other eleven languages are in [`composeResources/files/words`](composeApp/src/commonMain/composeResources/files/words/), one key per line. [`WordsTest`](composeApp/src/jvmTest/kotlin/com/eschouten/aidetector/ui/WordsTest.kt) fails when a language lacks a key, has one the code no longer uses, or loses a `{value}`.

## The API's types

[`ApiSchemaTest`](shared/src/jvmTest/kotlin/com/eschouten/aidetector/api/ApiSchemaTest.kt) checks the app's types against [config/api.schema.json](../config/api.schema.json), which the server generates from its FastAPI routes (`generate-schema`, see [config/README.md](../config/README.md)): every field exists there, a field the app needs is one the server always gives, and every choice is one of its values. Change the server, regenerate the schema, then the types here.

## Working on it

From `app/`, with a JDK 21:

```sh
./gradlew :shared:jvmTest :composeApp:jvmTest      # the API types, words and updates
./gradlew :composeApp:run                          # the desktop program; AIDETECTOR_SERVER=../detector/.venv/bin/aidetector
./gradlew :composeApp:wasmJsBrowserDistribution    # the app for browsers, which AIDETECTOR_APP points the server at
./gradlew :androidApp:assembleDebug                # with ANDROID_HOME
```

The iPhone app needs a Mac with Xcode: `cd iosApp && xcodegen`, then open the project. On Linux, `./gradlew -Pkotlin.native.enableKlibsCrossCompilation=true :composeApp:compileKotlinIosArm64` compiles its Kotlin, as CI does.

The installers are built by [distribution/build.py](../distribution/build.py), which runs `createDistributable` with the detector among the resources.
