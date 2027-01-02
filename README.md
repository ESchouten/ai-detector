# AI Detector

AI Detector watches your cameras on your own computer, records what it is asked to look for, and shows it in its app: on that computer, and in any browser on your network. Alerts on your phone, in its app, as a Telegram message or as a loud alarm, and a second check by an AI model are optional. Nothing runs on a server of ours.

## Install

Download the application for your computer from the latest **AI Detector** [release](https://github.com/ESchouten/ai-detector/releases).

| Computer | Download | Detection runs on |
| --- | --- | --- |
| Windows 10 22H2+ or Windows 11, x64 | `AI-Detector-VERSION-windows-x64-setup.zip` (extract, then run the setup) | A supported NVIDIA GPU when present, otherwise Windows ML |
| macOS 14+, Apple Silicon | `AI-Detector-VERSION-macos-arm64.dmg` (drag to Applications) | The Neural Engine |
| Ubuntu 22.04, 24.04 or 26.04, amd64 | `AI-Detector-VERSION-linux-amd64.deb` | The CPU; for an NVIDIA GPU use [Docker](#docker) |

The downloads are not signed with an Apple or Windows publisher certificate, so the system may ask for approval. Intel Macs and Windows on ARM are not supported. A Jetson runs the [container](#docker).

## Set up

Open **AI Detector**. Setup opens in its window, in English, Dutch, German, French, Spanish, Italian, Portuguese, Polish, Russian, Ukrainian, Turkish or Chinese.

1. **Which cameras are there?** The cameras on your network are found by themselves. A login that they ask for is asked once for all of them. You see a picture of each, and give it a name.
2. **What should it look for?** Tick it under each camera, such as heat or calving.
3. **Who gets the alerts?** Connect Telegram, or an alarm that rings a phone loudly. An Android phone with [the app](app/README.md#on-a-phone) gets them too. **Start watching** opens the app once the cameras are really being watched.

[Agrigate](https://github.com/ESchouten/agrigate) reads what milking robots and management systems know of your cows. Connect it under **Settings**, where one on your network is found automatically, and the start page shows what is coming up: which cows to fetch for milking, who is due to calve, who can come into heat and who needs a pregnancy check. An alert then says which cows it can be.

Recognising cows is experimental and off until you switch it on under **Settings → Experimental**. Agrigate, which also knows who comes out of a milking robot or a gate, can then give them their numbers.

Watching goes on when you close the window: AI Detector stays beside the clock. While it watches, the computer does not go to sleep by itself. Closing a laptop's lid still puts it to sleep, and so can a Windows laptop on its battery. The [app guide](app/README.md) describes everything after setup.

## Good to know

- **Other devices.** Under **Settings → Phones and computers** the app shows a code that you scan with a phone, or fill in at `http://aidetector.local/` or `http://<computer-IP>/` in a browser on the same network. If another program on the computer already uses port 80, the server moves to `:8070`, or the next number up; on Ubuntu it always does. The app shows the right address. The connection is not encrypted, so use a network you trust.
- **Opening at sign-in.** AI Detector opens when you sign in to the computer, without its window. **Settings → Updates and starting up** turns that off.
- **New versions.** On Windows and the Mac, AI Detector looks for one twice a day, and **Settings → Updates and starting up** installs it. Ubuntu updates it with the system's other software; if it was watching then, it goes on. A detector made from a preset gets better models by itself.
- **Your data.** Settings, models and recordings live outside the program, and uninstalling leaves them in place. Back up the whole folder:
  - Windows: `%LOCALAPPDATA%\AI Detector`
  - macOS: `~/Library/Application Support/AI Detector`
  - Linux: `~/.local/share/ai-detector`
- **Something wrong?** **Settings → Log and diagnostics** saves what a bug report needs, without passwords.
- **Coming from a release before 1.0?** Install [version 1.0](https://github.com/ESchouten/ai-detector/releases/tag/v1.0.11) first and choose **Use existing setup** there, then update.

## Docker

One image, `ghcr.io/eschouten/ai-detector`, holds the detector, its server, which starts and watches it as on a desktop, and the app for browsers. The [example Compose file](example/compose.yml) runs it on a Linux PC with an NVIDIA GPU and the NVIDIA Container Toolkit, or on a Jetson Orin or Thor with JetPack 7.2:

```sh
cd example
docker compose up -d
```

Open `http://localhost/` on that computer, or `http://<computer-IP>/` on another. The first one on another needs a code, which `docker compose logs` shows for five minutes after a start. Settings, models and recordings live in the folder beside the Compose file. The container uses the host's network so that the cameras on it can be found; update with `docker compose pull && docker compose up -d`. For preview builds, use the tag `preview` instead of `latest`. On a Jetson it is checked on an Orin Nano, not on a Thor.

### Start automatically on a Jetson or Linux PC

The Compose file starts the application again whenever Docker starts. Make Docker start with the computer, once:

```sh
sudo systemctl enable --now docker
```

It then watches from boot, also before anyone signs in. Keep `http://localhost/` as a bookmark or as the browser's start page to see it after login.

## Where to read on

| You want to | Read |
| --- | --- |
| Use the app after setup | [app/README.md](app/README.md) |
| Run or configure the detector by itself | [detector/README.md](detector/README.md) |
| Write or publish a preset | [config/README.md](config/README.md) |
| See how the parts fit together | [CONTRIBUTING.md](CONTRIBUTING.md#how-the-parts-connect) |
| Change the code | [CONTRIBUTING.md](CONTRIBUTING.md), then the [app](app/ARCHITECTURE.md) and [detector](detector/ARCHITECTURE.md) architecture |
| Build installers or release | [distribution/README.md](distribution/README.md) |
