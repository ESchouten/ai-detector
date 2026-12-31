# AI Detector

AI Detector watches your cameras on your own computer, records what a detector recognises, and shows it in your browser. Alerts on your phone, as a Telegram message or a loud alarm, and a second check by an AI model are optional. Nothing runs on a server of ours.

## Install

Download the application for your computer from the latest **AI Detector** [release](https://github.com/ESchouten/ai-detector/releases).

| Computer | Download | Detection runs on |
| --- | --- | --- |
| Windows 10 22H2+ or Windows 11, x64 | `AI-Detector-VERSION-windows-x64-setup.zip` (extract, then run the setup) | A supported NVIDIA GPU when present, otherwise Windows ML |
| macOS 14+, Apple Silicon | `AI-Detector-VERSION-macos-arm64.dmg` (drag to Applications) | The Neural Engine |
| Ubuntu 22.04, 24.04 or 26.04, amd64 | `AI-Detector-VERSION-linux-amd64.deb` | The CPU; for an NVIDIA GPU use [Docker](#docker) |

The downloads are not signed with an Apple or Windows publisher certificate, so the system may ask for approval. Intel Macs and Windows on ARM are not supported. A Jetson runs the [container](#docker).

## Set up

Open **AI Detector**. Setup opens in your browser, in English, Dutch, German, French, Spanish, Italian, Portuguese, Polish, Russian, Ukrainian, Turkish or Chinese. If no browser opens, go to [localhost](http://localhost/).

1. **Cameras.** The cameras found on your network are already ticked; cameras that need a login ask for it. Or paste an RTSP address. Check each picture and give the cameras a name.
2. **Detection.** Tick for each camera what it should watch for, such as heat or calving. **Detect something else** offers every preset with its settings.
3. **Start.** Choose who gets the alerts. **Start monitoring** opens Cameras once they are really being analysed.

Recognising cows is experimental and off until you switch it on under **Settings → Experimental**. [Agrigate](https://github.com/ESchouten/agrigate), which knows who comes out of a milking robot or a gate, can then give them their numbers; one on your network is found automatically.

Monitoring keeps running when you close the browser. While it is on, the Windows and Mac applications keep the computer from going to sleep by itself. Closing a laptop's lid still puts it to sleep, and so can a Windows laptop running on its battery; on Linux, switch automatic suspend off yourself. The [application guide](web/README.md) describes everything after setup.

## Good to know

- **Other devices.** Phones and computers on the same network open `http://aidetector.local/` or `http://<computer-IP>/` and connect with the code under **Settings → Devices**. If another program on the computer already uses that address, the application moves to the same address ending in `:8080`, or the next number up, and keeps it. The QR code under **Settings → Devices** always opens the right one. A phone can keep the application on its home screen. The connection is not encrypted, so use a network you trust.
- **Starting at login.** Windows asks at first launch, macOS has **Open at login** in the menu-bar menu, and the Ubuntu package adds a login entry.
- **Updates.** Mac and Windows have **Check for Updates** in the AI Detector menu; Ubuntu offers new versions with its own software updates. A detector made from a preset gets newer models by itself.
- **Your data.** Settings, models and recordings live outside the program, and uninstalling leaves them in place. Back up the whole folder:
  - Windows: `%LOCALAPPDATA%\AI Detector`
  - macOS: `~/Library/Application Support/AI Detector`
  - Linux: `~/.local/share/ai-detector`
- **Something wrong?** **Logs → Download diagnostics** bundles what a bug report needs.
- **Coming from a release before 1.0?** Install [version 1.0](https://github.com/ESchouten/ai-detector/releases/tag/v1.0.11) first and choose **Use existing setup** there, then update.

## Docker

One image, `ghcr.io/eschouten/ai-detector`, holds the web application and the detector it starts and supervises, as the desktop application does. The [example Compose file](example/compose.yml) runs it on a Linux PC with an NVIDIA GPU and the NVIDIA Container Toolkit, or on a Jetson Orin or Thor with JetPack 7.2:

```sh
cd example
docker compose up -d
```

Open `http://<computer-IP>/`. Settings, models and recordings live in the folder beside the Compose file. The container uses the host's network so the cameras on it can be found; update with `docker compose pull && docker compose up -d`. For preview builds, use the tag `preview` instead of `latest`. On a Jetson it is checked on an Orin Nano, not on a Thor.

### Start automatically on a Jetson or Linux PC

The Compose file starts the application again whenever Docker starts. Make Docker start with the computer, once:

```sh
sudo systemctl enable --now docker
```

Detection then runs from boot, also before anyone signs in. Keep `http://localhost/` as a bookmark or as the browser's start page to see it after login.

## Where to read on

| You want to | Read |
| --- | --- |
| Use the application after setup | [web/README.md](web/README.md) |
| Run or configure the detector by itself | [detector/README.md](detector/README.md) |
| Write or publish a preset | [config/README.md](config/README.md) |
| See how the parts fit together | [CONTRIBUTING.md](CONTRIBUTING.md#how-the-parts-connect) |
| Change the code | [CONTRIBUTING.md](CONTRIBUTING.md), then the [web](web/ARCHITECTURE.md) and [detector](detector/ARCHITECTURE.md) architecture |
| Build installers or release | [distribution/README.md](distribution/README.md) |
