# AI Detector app

The app of AI Detector: setup, live cameras, recordings, identities and settings. It is one app for the computer the detector runs on, every browser on the network, and Android and iPhone. The [complete application](../README.md) starts it; this guide covers using it after setup, and the [architecture guide](ARCHITECTURE.md) working on it.

## Where it runs

- **On the detector's computer** the app is the program you open. It starts the detector's server, starts it again when it stops, and stays in the tray or menu bar when you close its window, so monitoring goes on. **Settings → This computer** turns opening at sign-in on or off and, on Windows and macOS, looks for updates. **Previews too** also offers preview versions; turned off, a computer on a preview waits for the next official release.
- **In a browser** on the same network, open `http://aidetector.local/` or `http://<computer-IP>/`; the server serves the same app. A browser on another device pairs once with a code.
- **On a phone** the Android or iPhone app, which is not published yet, asks for the detector's address and a code once, and keeps both.

Codes come from **Settings → Phones and computers** on the detector's computer. A code is valid for five minutes, and a paired device can be removed there. The connection is not encrypted, so use a network you trust.

## Using the app

The tabs are **Live**, **Recordings**, **Identities** (once a kind is recognised) and **Settings**. The bar above every page says how monitoring goes, and pauses or starts it.

### Monitoring

- A camera counts as monitored only when fresh pictures are analysed by every detector on it. A started program is no proof.
- Closing the window or the browser leaves monitoring running. **Pause** keeps it paused, also after a restart.
- A detector that stops is started again by itself; the bar says why it stopped and when it tries again. Alerts that could not be delivered stay in the bar until one gets through.
- **Settings → Heartbeat** is an address the detector calls while it watches, so a monitor such as Uptime Kuma or Healthchecks can warn you when the computer stops. It is the only warning that works while the computer is off.

### Live and cameras

**Live** shows every camera with the newest detection boxes, and for a recognised kind who is who. A camera opens larger with its own state.

**Settings → Camera history** shows per camera when it was really watched over the last hour, day or week, with every recording as a mark on the same line. A gap says why: the camera was offline, monitoring was paused, or AI Detector was not running. History is kept for thirty days.

A camera whose network address changes is found again: after two minutes without pictures the server searches the network, and when it finds the camera at exactly one other address it watches it there. A fixed address in the router avoids the interruption.

### Detectors and presets

A detector made from a preset follows it under **Follow new versions of the preset**: a newer model arrives within a day or at the next start, while cameras, alerts and the AI check stay as set. A preset can have more than one mode, such as a lower-power one that looks less often.

**Only a part** on a camera of a detector limits it to an area: tap the corners of the part to watch. A detection counts when the middle of its box is inside.

### Recordings

- The chips filter by category and by result. **Right** and **Wrong** on a recording are your own verdict; **As the check said** takes it back.
- **Download these recordings** saves a ZIP of what the filter shows. **Remove** deletes one recording from the computer, after asking once.
- A recording of a recognised kind says who is in it.

### Alerts

Under **Settings → Alerts**, and in the third step of setup:

- **Add a Telegram chat**: paste a BotFather token once and open the link in Telegram, for yourself, a group or a channel. Alerts carry buttons that save your verdict. **Quiet hours** make alerts in a period of the day arrive without sound.
- **The phone alarm** rings a phone loudly through the free ntfy app, without an account: subscribe to the name the app shows and confirm the test alarm. Every phone subscribed to that name rings, so keep it to yourself. A quiet message can also tell when a camera is no longer watched.

### AI check

**Settings → AI check** connects an AI service that looks at each event again before the alert goes. A connection is saved once and used by any number of detectors, each with its own question.

### Backup, recovery and storage

- **Settings → Backup** saves the settings as a ZIP, with camera passwords and alert tokens, and without recordings, models or paired devices. **Restore** there, and **Set up before?** in the first step of setup, put a backup in place, also one of version 1.0.
- When the settings cannot be read, the app says why and offers to go back to the last valid settings or to restore a backup.
- **Settings → Logs and diagnostics** shows what the detector wrote, and downloads a bundle for a bug report. Look at it before sharing: it holds paths and camera addresses.
- **Settings → Storage** shows free space and removes recordings older than a date you choose. Nothing deletes recordings by itself.

### Language

English, Nederlands, Deutsch, Français, Español, Italiano, Português, Polski, Русский, Українська, Türkçe and 简体中文. An installation takes the language of the device that set it up, also for its Telegram messages; change it under **Settings → Language**. Logs and the detector's own messages stay in English.
