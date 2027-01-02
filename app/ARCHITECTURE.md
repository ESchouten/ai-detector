# App architecture

One Compose Multiplatform app for the computer that watches, browsers, Android and iPhone. It holds nothing of its own beyond what is about one device: what it shows and changes goes through the server's API (`aidetector --serve`, [detector/src/aidetector/server](../detector/src/aidetector/server/)), under `/api/v1`, and one live connection.

## Where things are

All of it is one Gradle module, [`composeApp`](composeApp/), in the package `com.eschouten.aidetector`:

| Part | What it has |
| --- | --- |
| [`api`](composeApp/src/commonMain/kotlin/com/eschouten/aidetector/api/) | The server's API: [`Api`](composeApp/src/commonMain/kotlin/com/eschouten/aidetector/api/Api.kt) has a function for each call, which answers or throws a `Problem`, and the types beside it |
| [`app`](composeApp/src/commonMain/kotlin/com/eschouten/aidetector/app/) | What the app knows: [`Session`](composeApp/src/commonMain/kotlin/com/eschouten/aidetector/app/Session.kt) the settings and how watching goes, `Live` what the cameras show, `found` which servers are on the network of a phone, and `Inbox` the alerts that a phone got |
| [`texts`](composeApp/src/commonMain/kotlin/com/eschouten/aidetector/texts/) | Languages, and dates and sizes as people write them |
| [`ui`](composeApp/src/commonMain/kotlin/com/eschouten/aidetector/ui/) | What pages are made of: the theme, buttons, fields, the tag with a name, the live picture, the floor map |
| [`screens`](composeApp/src/commonMain/kotlin/com/eschouten/aidetector/screens/) | The pages of the app: `Today` with `Matters`, `Site` with `Moment`, `Recordings`, `Search` with `One`, and the settings |
| [`Routes.kt`](composeApp/src/commonMain/kotlin/com/eschouten/aidetector/Routes.kt), [`Shell.kt`](composeApp/src/commonMain/kotlin/com/eschouten/aidetector/Shell.kt), [`App.kt`](composeApp/src/commonMain/kotlin/com/eschouten/aidetector/App.kt) | The way between them, what stands beside each other, and what comes before: connecting, or settings that cannot be read |
| [`desktop`](composeApp/src/jvmMain/kotlin/com/eschouten/aidetector/desktop/), [`browser`](composeApp/src/wasmJsMain/kotlin/com/eschouten/aidetector/browser/), [`android`](composeApp/src/androidMain/kotlin/com/eschouten/aidetector/android/), [`ios`](composeApp/src/iosMain/kotlin/com/eschouten/aidetector/ios/) | Where it runs. Each fills in [`Platform`](composeApp/src/commonMain/kotlin/com/eschouten/aidetector/ui/Platform.kt): links, files, and what is kept on the device |
| [`skikoMain`](composeApp/src/skikoMain/kotlin/com/eschouten/aidetector/) | What goes for all of them but Android: Skia draws the app there, and live pictures are given back to it at once |

[`androidApp`](androidApp/) and [`iosApp`](iosApp/) are the shells that a phone installs. The first is only part of the build where there is an Android SDK (`ANDROID_HOME`), and `xcodegen` makes the Xcode project of the second.

## How it follows the server

`GET /snapshot` has everything a person set, in the words of the language that is asked for, and every change answers with it anew. So no page keeps settings of its own, and a page is a function of the session.

The live connection carries the rest. The app says which cameras are on the screen, and gets their pictures and what is found on them, how watching goes, and a revision of the settings, the recordings and the individuals. When a revision changes, by somebody else or by the detector, whatever shows that part reads it again. When the connection breaks, the app connects again and says so if it takes more than a few seconds.

A page starts what a person asks for as [`Work`](composeApp/src/commonMain/kotlin/com/eschouten/aidetector/ui/Work.kt), which shows that it is busy, or the `Problem`, in one way everywhere. It goes on when the page closes.

## Pages

The app is about those who need somebody, and not about its cameras or recordings. `GET /attention` has what asks for a person now, [bundled by whom it is about](../detector/ARCHITECTURE.md#what-asks-for-a-person), and each answer to what somebody does about it has it anew.

- [`Pages`](composeApp/src/commonMain/kotlin/com/eschouten/aidetector/Routes.kt) holds what is open, each kind of page once, so going back leads out of it and not through everything one looked at. `wayTo` says what lies under a page that is opened by its address.
- [`Shell`](composeApp/src/commonMain/kotlin/com/eschouten/aidetector/Shell.kt) shows one page at a time below 720 dp. From there on `beside` puts a list beside what was chosen in it, and lets a camera, a recording or the list of recordings have all the room. From 1320 dp **Today** has a third part, one of the individuals.
- What the cameras show now and what they recorded are one place, `Route.Site`, with a `View` of which one, or of all without it. Its recordings are those of the list that one came from.
- A picture with what there is to say of it, live, recorded or of one of the individuals, has one form: `Viewer` puts the words beside it where there is room, and else below it.
- Who somebody is looks the same everywhere: [`NameTag`](composeApp/src/commonMain/kotlin/com/eschouten/aidetector/ui/NameTag.kt), yellow with a check mark behind the name, or white with a question mark while that is a guess. It lies beside whom it is of, with a line to a dot on them, on the side where it covers the least of anybody (`Beside`), so that one can still see who it is. The detector draws the same tag on the pictures that it sends (`adapters/media/annotation.py`): change both together. On a picture and on the floor plan, [`Marks`](composeApp/src/commonMain/kotlin/com/eschouten/aidetector/ui/Marks.kt) keeps the tags apart, and tells who is tapped.

## Texts

The English texts stand in the code, as `t("Search again")`, with `{name}` for a value and `counted(count, "{count} camera", "{count} cameras")` for a number. Those of the other languages are found by them, in [`texts/<language>.json`](composeApp/src/commonMain/composeResources/files/texts/). `TextsTest` fails when a language lacks a text, has one that is not used any more, or loses a value.

- What is recognised is a value too: `t("Recognise {many}", "many" to kind.many)`. Its words, and what its detectors look for, are in [`config/kind/`](../config/README.md), so nothing in the app is about cows.
- Write for a farmer: short, everyday words, and neutral rather than chatty. Name a thing in one way everywhere.
- Codes of what went wrong come from the server, and `texts/Problems.kt` says what each means and what to do about it.

Sofia Sans is the app's typeface. A browser has none for Chinese, so that comes from Google Fonts when Chinese is chosen there.

## On the computer that watches

[`Main.kt`](composeApp/src/jvmMain/kotlin/com/eschouten/aidetector/desktop/Main.kt) is the program that people install. The frozen detector lies among its resources, and is also the server.

- [`LocalServer`](composeApp/src/jvmMain/kotlin/com/eschouten/aidetector/desktop/LocalServer.kt) runs `aidetector --serve --attached`, starts it again when it stops, and has it finish what it does when the app quits. A server that already runs for the same data folder (`server.json`) is used instead.
- [`OneApp`](composeApp/src/jvmMain/kotlin/com/eschouten/aidetector/desktop/OneApp.kt) lets a second start show the window of the first, or quit it (`--quit`).
- [`SignIn`](composeApp/src/jvmMain/kotlin/com/eschouten/aidetector/desktop/SignIn.kt) opens it at sign-in, with `--background`: by the registry on Windows, a LaunchAgent on the Mac, and an autostart entry on Ubuntu.
- [`Updater`](composeApp/src/jvmMain/kotlin/com/eschouten/aidetector/desktop/Updater.kt) finds new versions in the signed list that `release.json` names, checks the package, and has Velopack put it in place. [How updates are trusted](../distribution/README.md#how-updates-are-trusted) has the rest.

It goes on without its window, and where the system shows no icon beside the clock also without that.

## On a phone

A phone has a key where a browser has a cookie, and `PhoneApp` keeps it with the address of the server. That address is in the code to scan, and the server also says it on the network, as the service "AI Detector" (`Platform.nearby`). While the server does not answer, the app looks there for the one that its key fits, because a computer can get another address.

Android scans with the scanner of Google Play services, which runs outside the app, so nobody is asked for the camera. A phone without it fills in the address and the code.

Alerts reach an Android phone as [Web Push](../detector/ARCHITECTURE.md#alerts-on-phones), which needs no account and no project at Google. The [UnifiedPush](https://unifiedpush.org) libraries register the phone with Google Play services, or with an app such as ntfy where those are missing, and decrypt what comes in. `AlertService` hears it while the app is closed. [`Inbox`](composeApp/src/commonMain/kotlin/com/eschouten/aidetector/app/Inbox.kt) keeps each event in a folder of its own, puts the parts of its clip together, and tells the server what a person made of it once that answers. `Notifications` shows one for all that is about the same. Each time that the app reaches its server, `reached` brings that up to date with where the phone gets its messages.

The app for Android is in no store, so [`Updater`](composeApp/src/androidMain/kotlin/com/eschouten/aidetector/android/Updater.kt) brings it up to the version of its server, from the same release. Android checks that the same key signed both. It asks the person the first time. After that the app may do it unseen, and from Android 14 on it tells when nobody uses the app.

## Tests

The tests run on the JVM, against the real screens and a server of their own:

- `ApiTest` makes every call of the app, and checks what it sends and reads against [config/api.schema.json](../config/api.schema.json), which the server generates from its routes. After a change of the server, generate that file again ([config/README.md](../config/README.md)), and the test says what to change here.
- `AppTest` and the tests of `screens` do what a person does. `MadeUp` is an installation that answers what a test says, and otherwise as little as the API's description allows.
- `desktop` has the server's program, a second start, and updates, with a stand-in for each other program.

## Working on it

From `app/`, with a JDK 21:

```sh
./gradlew :composeApp:jvmTest                      # the tests
./gradlew :composeApp:run                          # the desktop app
./gradlew :composeApp:wasmJsBrowserDistribution    # the app for browsers
./gradlew :androidApp:assembleDebug                # with ANDROID_HOME
```

The desktop app needs a server: set `AIDETECTOR_SERVER=../detector/.venv/bin/aidetector`, and `AIDETECTOR_DATA_DIR` to a folder to try things in. That server gives browsers the app that the third command built.

The iPhone app needs a Mac with Xcode: `cd iosApp && xcodegen`, then open the project. Elsewhere, `./gradlew :composeApp:compileKotlinIosArm64` compiles its Kotlin, as CI does.

[distribution/build.py](../distribution/build.py) builds what people install.
