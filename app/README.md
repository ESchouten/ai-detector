# AI Detector app

The app of AI Detector: what asks for you, the cameras and what they recorded, who is recognised, and all settings. It is the same app on the computer that watches, in a browser, and on a phone. The [README](../README.md) covers installing it and the first setup, and the [architecture guide](ARCHITECTURE.md) working on it.

## Where it runs

- **On the computer that watches**, it is the program you open. Closing its window does not stop it: it stays beside the clock, and goes on watching. **Quit AI Detector** there stops it.
- **In a browser** on the same network, the same app opens at the address under **Settings → Phones and computers**. On a phone, add it to the home screen to open it like an app.
- **As an app for Android**, which also [alerts you away from home](#on-a-phone). There is one for iPhone too, which is not in the App Store yet. Both find the computer on your network, also when that gets another address later. On Android, **Scan the code** connects it at once.

Another device needs a code once, which that same page shows, also as a QR code. A code is valid for five minutes, for one device. Connected devices are listed there and can be removed. The connection is not encrypted, so use a network you trust.

## On a phone

The Android app is in no store. Open AI Detector in the browser of the phone, tap **Download**, and allow the browser to install it.

- **Alerts** come with a picture and a clip of eight seconds, wherever the phone is, and without an account anywhere. They go by way of Google's push service, encrypted so that only your phone can read them. The app asks for them once it is connected; **Who gets the alerts** has a switch for each phone, and what they hear of. Tap one to see the clip. **Correct** and **Not right** are under it, and AI Detector hears what you chose once the phone is on its network again.
- **Away from home**, the app shows the alerts that this phone got, the last hundred. For the cameras and all recordings, the phone has to be on the network of AI Detector.
- **Loud** are those for which somebody has to go at once, such as a calving: they sound like the alarm clock of the phone, also when it is silent. The settings of the phone have a sound for each detector.
- **New versions** go along with those of AI Detector. The app offers one on **Today**; the first time, Android asks whether it may install apps. From Android 14 on, it installs the next ones by itself when nobody uses it.

A phone without Google Play services gets alerts when it has an app that passes them on, such as ntfy. A clip is left out when many alerts come at once, and is in the recording.

## Finding your way

**Today**, **The barn**, **Recordings** and, once cows are [recognised](#settings), **Cows** are at the left on a computer or a tablet, and at the bottom on a phone. There a page fills the screen; where there is more room, a list stays beside what you choose in it. **Today** has the cameras beside it, and on a wide screen one of the cows too. The words for who is watched and where come from [their kind](../config/README.md#kinds): without a kind, such as at a gate, it says **Cameras** instead of **The barn**, and **Cows** is not there.

### Today

What asks for you now, and nothing else. All that was recorded of one cow in a day is one matter here: 412 is in heat, since 05:12, five times. Below it is what [Agrigate](https://github.com/ESchouten/agrigate) knows of her that matters for this, and when it is best done, by a rule of thumb.

- **Correct** and **Not right** say what you make of it, as the buttons under an alert do. A detector that learns from reviews learns from both. What was reviewed on Telegram asks for nobody here any more.

Often nobody knows yet which cow it was. Those are together: one picture large, with its camera and time, and the others small below it to choose from. **All seen** is for whoever looked at them without judging each. A calving stays by itself, with its camera. With Agrigate, such an alert also says which cows it can be: those who are expected to calve, or can come into heat.

**Coming up** shows what Agrigate says is ahead: which cows have to be fetched for milking, who is expected to calve, can come into heat, needs a pregnancy check, can be dried off or is not inseminated yet, the one that can wait least first. Tap one for all of them, or a cow for what is known of her. No cow has to be recognised for this. Once they are, it also says on which camera each was seen last.

A cow has to be fetched when her last milking was more than 12 hours ago. The milking robot or its program tells that, as far as [Agrigate can read it](https://github.com/ESchouten/agrigate/blob/main/docs/api.md). When it is so for more than a quarter of the herd, as just before milking in a parlour, nobody is listed.

The app records nothing in the farm's own system, such as an insemination or a calving.

**Earlier** has what people said about it in the last days, how long the best time still lasts, and which cows nobody did anything about within a day. A wrong tap can be undone there for an hour.

**Who is this?** asks for a name when somebody who matters now has none, or when a name does not fit how a cow looks.

At night, a phone that has the app open shows what cannot wait over everything else, dark and with large buttons. **Seen** closes it on that phone alone, so that others still get to see it. **Again in 15 min** has the phone alarm ring once more.

When nothing is watched, or something is wrong, the first lines say so, with what you can do about it. Tap them for more: **Pause** stops watching, also after a restart, until somebody starts it again. A detector that stops by itself is started again. A camera that gets another address on the network is looked for after two minutes, and watched there when it is found; a fixed address in the router avoids the interruption.

### The barn

All cameras at once, with how it goes at each and how many cows are in view, and what was recorded last. A camera where somebody has to go now has a red dot. Tap one to see it large, with the others a tap away above it.

The name of whoever is recognised is beside them, with a line to a dot on them: yellow with a check mark when it is sure of the name, white with a question mark while it is a guess. On a large picture, tap somebody without a name to say who it is; from then on they are recognised. At first names are only suggested, until enough cows were seen on several days.

**Looks for**, beside the picture or below it, sets what that camera looks for, and leads to the rest of its settings. It also shows when the camera was really watched in the last 24 hours, with every recording on the same line. A gap says why: the camera was offline, somebody paused, or AI Detector was not running. A camera counts as watched only when every detector on it looks at fresh pictures. **The last days**, at **Recordings**, has the same for all cameras, and thirty days are kept.

**Floor plan** is there when cameras see the same floor: that floor from above, with everybody who walks there. The app draws it from how they go from one camera to the other, and cannot tell whether it is right everywhere, so compare it with the barn.

### Recordings

Everything that was recorded, newest first, by what was seen, the result, the camera and the days. Tap one to see it large, and go to the next one with a swipe or an arrow key. Below it you say whether it was right. **Save recordings** makes a ZIP of what the filter shows, or of only the photos, to improve a model with. Recordings are kept until you remove them, there or under **Settings → Storage**.

### Cows

Type a number or name to find one. Her page has a picture that follows her while a camera sees her, or else where and when she was last seen, what asks for you now, what happened since she calved, what Agrigate knows, and her recordings. [The file of her kind](../config/README.md#what-there-is-to-tell-of-one) says which of what Agrigate knows is shown, and in which words. The pictures that she is recognised by are at the bottom: tap one that shows another cow to say who that is. The menu gives her another name, or forgets her.

## Settings

What a camera looks for is set at that camera. The rest is behind the gear on **Today**:

- **Who gets the alerts** has the phones with [the app](#on-a-phone), and connects phones, groups and channels on Telegram, with quiet hours in which messages come without sound. Under an alert are buttons to review it. Of a cow whose name is known, the raised tail, the calving and the calf each give one alert a day; all of it is still recorded. The **phone alarm** rings loudly, also at night, with the free ntfy app. Whoever knows the name of the alarm can hear it, so keep it to yourself.
- **Agrigate** reads what milking robots and management systems know of the cows, for what is coming up and for whom an alert can be about. Once cows are recognised, it also gives them their name as they leave a milking robot or a feeding station. The exit is found automatically, or tap it in the picture. The page also shows whether the systems that Agrigate reads still answer, such as T4C. Once one is gone for five minutes, for example because its password was changed, **Today** says so.
- **Phones and computers** connects them.
- **Check by an AI** connects a service that looks at a recording before anybody gets an alert. That is for heat: calvings it does not recognise reliably enough yet, so those are told without it. A connection to Google asks its free models in turn, each with a daily limit of its own, and takes newer ones with an update unless you chose others.
- **Language and appearance** sets the language for every device and the alerts, and light or dark for this one.
- **Updates and starting up**, only on the computer itself, has new versions and opening at sign-in. **Previews too** also offers previews; turned off, a computer on a preview waits for the next official release.
- **Storage** shows what takes space, and removes old recordings and unused models.
- **Backup** saves all settings in one file, with the passwords of the cameras in it, and without recordings and names. It also restores one, also of version 1.0, which the first step of setup offers too.
- **Warning when it stops** has a service such as Healthchecks.io or Uptime Kuma warn you when it hears nothing any more. Nothing else can warn you when the computer is off.
- **Experimental** has **Recognise cows**, which can make mistakes and can still change, so it is off until you switch it on and choose cameras that show them well. From then on the app speaks of single cows. They can also get their name by the number on their ear tag; the app says so when the picture of a camera is too small to read that in. Switching it off keeps the names and pictures.
- **Cameras** adds, renames and removes them. For a new address you see its picture first.
- **What to look for** has every detector: on which cameras, in the whole picture or a part of it, who is told, and whether an AI checks it first. **What counts** switches off what you do not want to hear of, such as the calf after a calving: it is then not recorded and gives no alerts, also with a newer model. For calvings a raised tail can be switched on, often the first sign. A tail can stay up for hours after the calving too, and each ten minutes of it can give an alert, so it begins off, and the app does not call it a calving. **Variant** chooses a lighter one for a computer that cannot keep up, or another that comes with it, such as one on trial. With **Use better models automatically**, it gets a newer model within a day. What you changed of its settings under **Settings as text** stays, and is named here, until you switch **Keep changed settings** off.
- **Log and diagnostics** shows what the detector writes, and saves a file for whoever helps you, without passwords and keys.
- **Settings as text** has everything, also what has no page of its own.

When the settings cannot be read, the app says why, and offers to go back to the last ones that worked or to restore a backup.

The app speaks English, Nederlands, Deutsch, Français, Español, Italiano, Português, Polski, Русский, Українська, Türkçe and 简体中文. A new installation takes the language of the device that sets it up. The log stays in English.
