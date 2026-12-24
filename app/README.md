# AI Detector app

The app of AI Detector: live cameras, recordings, who is recognised, and all settings. It is the same app on the computer that watches, in a browser, and on a phone. The [README](../README.md) covers installing it and the first setup, and the [architecture guide](ARCHITECTURE.md) working on it.

## Where it runs

- **On the computer that watches**, it is the program you open. Closing its window does not stop it: it stays beside the clock, and goes on watching. **Quit AI Detector** there stops it.
- **In a browser** on the same network, the same app opens at the address under **Settings → Phones and computers**. On a phone, add it to the home screen to open it like an app.
- **As an app for Android and iPhone**, which is not in the stores yet.

Another device needs a code once, which that same page shows, also as a QR code. A code is valid for five minutes, for one device. Connected devices are listed there and can be removed. The connection is not encrypted, so use a network you trust.

## The pages

Everything is under **Live**, **Recordings**, **Cows** (once they are recognised) and **Settings**.

### Live

Every camera, with what is found drawn on it and who is who. Open one to see it large, what is looked for there and its latest recordings. When nothing is watched, or something needs attention, it says so above the cameras, with what you can do about it.

**Where is 412?** Type a name or number at the top, once somebody has one. The camera that shows it now appears with a line around it, and otherwise where and when it was last seen.

**Floor plan** unfolds the floor from above when cameras see the same floor, with everybody who walks there marked as on the cameras: a tick after a name, or a question mark while it is a guess. The app draws it from how they go from one camera to the other, and cannot tell whether it is right everywhere, so compare it with the barn. Each device remembers whether it was open.

**The last days**, behind the clock at the top, shows for each camera when it was really watched, with every recording on the same line. A gap says why: the camera was offline, somebody paused, or AI Detector was not running. A camera counts as watched only when every detector on it looks at fresh pictures. Thirty days are kept.

**Pause** under the state of watching stops it, also after a restart, until somebody starts it again. A detector that stops by itself is started again. A camera that gets another address on the network is looked for after two minutes, and watched there when it is found; a fixed address in the router avoids the interruption.

### Recordings

Filter them by what was seen, the result, the camera and the days. In a recording, **Correct** or **False alarm** is your own review, and it says who is in it. **Save recordings** makes a ZIP of what the filter shows, or of only the photos, to improve a model with. Recordings are kept until you remove them, there or under **Settings → Storage**.

### Cows

Whoever is recognised, by name or number: where they are now, live, or when they were last seen, their pictures, and what [Agrigate](https://github.com/ESchouten/agrigate) knows about them. Tap one in the picture of a camera to say who it is; from then on it is recognised. At first names are only suggested, until enough of them were seen on several days. When a picture shows another one, tap it to say who that is.

## Settings

- **Cameras** adds, renames and removes them. For a new address you see its picture first.
- **What to look for** has a detector for each thing: on which cameras, in the whole picture or a part of it, who is told, and whether an AI checks it first. **Load on the computer** chooses a lighter or heavier variant. With **Use better models automatically**, it gets a newer model within a day.
- **Recognise cows** turns recognising on for cameras that show them well, and has them named by the number on their ear tag. **Identity providers** are other systems that know who is somewhere: Agrigate gives cows their name as they leave a milking robot or a feeding station. The exit is found automatically, or tap it in the picture.
- **Alerts** connects phones, groups and channels on Telegram, with quiet hours in which messages come without sound. Under an alert are buttons to review it. The **phone alarm** rings loudly, also at night, with the free ntfy app. Whoever knows the name of the alarm can hear it, so keep it to yourself.
- **Check by an AI** connects a service that looks at a recording before anybody gets an alert.
- **Phones and computers** connects them.
- **Language and appearance** sets the language for every device and the alerts, and light or dark for this one.
- **Storage** shows what takes space, and removes old recordings and unused models.
- **Backup** saves all settings in one file, with the passwords of the cameras in it, and without recordings and names. It also restores one, also of version 1.0, which the first step of setup offers too.
- **Warning when it stops** has a service such as Healthchecks.io or Uptime Kuma warn you when it hears nothing any more. Nothing else can warn you when the computer is off.
- **This computer**, only on the computer itself, has opening at sign-in and new versions. **Previews too** also offers previews; turned off, a computer on a preview waits for the next official release.
- **Log and diagnostics** shows what the detector writes, and saves a file for whoever helps you, without passwords and keys.
- **Settings as text** has everything, also what has no page of its own.

When the settings cannot be read, the app says why, and offers to go back to the last ones that worked or to restore a backup.

The app speaks English, Nederlands, Deutsch, Français, Español, Italiano, Português, Polski, Русский, Українська, Türkçe and 简体中文. A new installation takes the language of the device that sets it up. The log stays in English.
