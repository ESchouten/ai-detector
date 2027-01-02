// What a person can set, and the pages of it that are short.
package com.eschouten.aidetector.screens

import androidx.compose.material3.Switch
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.input.KeyboardType
import com.eschouten.aidetector.Editable
import com.eschouten.aidetector.LocalElsewhere
import com.eschouten.aidetector.LocalPages
import com.eschouten.aidetector.Route
import com.eschouten.aidetector.SettingsPage
import com.eschouten.aidetector.Unsaved
import com.eschouten.aidetector.api.Snapshot
import com.eschouten.aidetector.texts.LANGUAGES
import com.eschouten.aidetector.texts.bytes
import com.eschouten.aidetector.texts.counted
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.texts.today
import com.eschouten.aidetector.ui.Ask
import com.eschouten.aidetector.ui.Block
import com.eschouten.aidetector.ui.Buttons
import com.eschouten.aidetector.ui.ChoiceLine
import com.eschouten.aidetector.ui.Field
import com.eschouten.aidetector.ui.Glyph
import com.eschouten.aidetector.ui.Group
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.Line
import com.eschouten.aidetector.ui.LocalLook
import com.eschouten.aidetector.ui.LocalPlatform
import com.eschouten.aidetector.ui.LocalRoom
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.Look
import com.eschouten.aidetector.ui.MainButton
import com.eschouten.aidetector.ui.Note
import com.eschouten.aidetector.ui.OneOf
import com.eschouten.aidetector.ui.Page
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.QuietButton
import com.eschouten.aidetector.ui.Section
import com.eschouten.aidetector.ui.SideButton
import com.eschouten.aidetector.ui.Tone
import com.eschouten.aidetector.ui.loaded
import com.eschouten.aidetector.ui.rememberWork

private const val SITE = "https://github.com/ESchouten/ai-detector"

@Composable
fun SettingPage(page: SettingsPage) = when (page) {
  SettingsPage.Cameras -> CamerasPage()
  SettingsPage.Detectors -> DetectorsPage()
  SettingsPage.Recognising -> RecognisingPage()
  SettingsPage.Alerts -> AlertsPage()
  SettingsPage.Agrigate -> AgrigatePage()
  SettingsPage.Ai -> AiPage()
  SettingsPage.Devices -> DevicesPage()
  SettingsPage.Storage -> StoragePage()
  SettingsPage.Backup -> BackupPage()
  SettingsPage.Language -> LanguagePage()
  SettingsPage.Heartbeat -> HeartbeatPage()
  SettingsPage.Computer -> ComputerPage()
  SettingsPage.Log -> LogPage()
  SettingsPage.Text -> TextPage()
  SettingsPage.About -> AboutPage()
}

@Composable
fun EditPage(what: Editable, id: String?) = when (what) {
  Editable.Camera -> CameraEditor(id)
  Editable.Detector -> DetectorEditor(id)
  Editable.Phones -> PhonesEditor()
  Editable.Chat -> ChatEditor(id)
  Editable.Alarm -> AlarmEditor()
  Editable.Ai -> AiEditor(id)
}

/** What is told apart, or could be. */
val Snapshot.recognisable get() = kinds.filter { kind -> kind.recognition != null || identityPresets.any { it.kind == kind.id } }

val SettingsPage.title: String
  @Composable get() = when (this) {
    SettingsPage.Cameras -> t("Cameras")
    SettingsPage.Detectors -> t("What to look for")
    SettingsPage.Recognising -> t("Recognise {many}", "many" to (LocalSession.current.snapshot.recognisable.singleOrNull()?.many ?: t("individuals")))
    SettingsPage.Alerts -> t("Who gets the alerts")
    SettingsPage.Agrigate -> "Agrigate"
    SettingsPage.Ai -> t("Check by an AI")
    SettingsPage.Devices -> t("Phones and computers")
    SettingsPage.Storage -> t("Storage")
    SettingsPage.Backup -> t("Backup")
    SettingsPage.Language -> t("Language and appearance")
    SettingsPage.Heartbeat -> t("Warning when it stops")
    SettingsPage.Computer -> t("Updates and starting up")
    SettingsPage.Log -> t("Log and diagnostics")
    SettingsPage.Text -> t("Settings as text")
    SettingsPage.About -> t("About AI Detector")
  }

private val SettingsPage.icon: ImageVector
  get() = when (this) {
    SettingsPage.Cameras -> Icons.Live
    SettingsPage.Detectors -> Icons.Detector
    SettingsPage.Recognising -> Icons.Names
    SettingsPage.Alerts -> Icons.Alerts
    SettingsPage.Agrigate -> Icons.Agrigate
    SettingsPage.Ai -> Icons.Ai
    SettingsPage.Devices -> Icons.Devices
    SettingsPage.Storage -> Icons.Storage
    SettingsPage.Backup -> Icons.Backup
    SettingsPage.Language -> Icons.Language
    SettingsPage.Heartbeat -> Icons.Heartbeat
    SettingsPage.Computer -> Icons.Computer
    SettingsPage.Log -> Icons.Log
    SettingsPage.Text -> Icons.Text
    SettingsPage.About -> Icons.Info
  }

/** How it is set now, in a few words. */
@Composable
private fun SettingsPage.now(): String? {
  val session = LocalSession.current
  val snapshot = session.snapshot
  fun all(names: List<String>, none: String) = names.joinToString().ifEmpty { none }
  return when (this) {
    SettingsPage.Cameras -> counted(snapshot.cameras.size, "{count} camera", "{count} cameras")
    SettingsPage.Detectors -> all(snapshot.detectors.filterNot { it.brought }.map { it.name }, t("Nothing yet"))
    SettingsPage.Recognising -> {
      val cameras = snapshot.kinds.flatMap { it.recognition?.cameras.orEmpty() }.distinct().size
      if (snapshot.kinds.none { it.recognition != null }) t("Off") else counted(cameras, "On {count} camera", "On {count} cameras")
    }
    SettingsPage.Alerts -> all(snapshot.phones + snapshot.recipients.map { it.name } + listOfNotNull(snapshot.alarm?.let { t("Phone alarm") }), t("Nobody gets an alert"))
    SettingsPage.Agrigate -> snapshot.agrigate?.let { hostOf(it.url) } ?: t("Not connected")
    SettingsPage.Ai -> all(snapshot.connections.map { it.name ?: it.model.first() }, t("Off"))
    SettingsPage.Storage -> loaded("storage", session.revisions?.recordings) { session.api.storage() }.value?.let { t("{size} free", "size" to bytes(it.free)) }
    SettingsPage.Language -> LANGUAGES[snapshot.language]
    SettingsPage.Heartbeat -> if (snapshot.heartbeat == null) t("Off") else t("On")
    else -> null
  }
}

@Composable
fun SettingsList() {
  val snapshot = LocalSession.current.snapshot
  val computer = LocalPlatform.current.computer
  @Composable
  fun Pages(title: String?, vararg shown: SettingsPage?) = Group(title) { shown.filterNotNull().forEach { To(it) } }
  Page(t("Settings")) {
    Pages(null, SettingsPage.Cameras, SettingsPage.Detectors, SettingsPage.Alerts, SettingsPage.Ai, SettingsPage.Agrigate.takeIf { snapshot.agrigated != null })
    Pages(null, SettingsPage.Devices, SettingsPage.Language)
    Pages(t("This computer"), SettingsPage.Computer.takeIf { computer != null }, SettingsPage.Storage, SettingsPage.Backup, SettingsPage.Heartbeat)
    if (snapshot.recognisable.isNotEmpty()) Experimental()
    Pages(t("More"), SettingsPage.Log, SettingsPage.Text, SettingsPage.About)
  }
}

/** Leads to a page, which stands beside this where there is room. */
@Composable
private fun To(page: SettingsPage, trailing: @Composable () -> Unit = { Glyph(Icons.Next) }) {
  val pages = LocalPages.current
  val open = when (val current = pages.current) {
    is Route.Setting -> current.page
    is Route.Edit -> current.what.page
    else -> SettingsPage.entries.first()
  }
  Line(page.title, page.now(), page.icon, onClick = { pages.go(Route.Setting(page)) }, chosen = page == open && !LocalRoom.current.phone) { trailing() }
}

/** Off until a person turns it on, which is choosing who and where. The rest of the app speaks of it
 *  only from then on. */
@Composable
private fun Experimental() = Group(t("Experimental"), t("Still being tried out: it can make mistakes, and how it works can change.")) {
  val pages = LocalPages.current
  val told = LocalSession.current.snapshot.shownKinds
  val work = rememberWork()
  var stopping by remember { mutableStateOf(false) }
  val page = SettingsPage.Recognising
  val title = page.title
  To(page) {
    Switch(told.isNotEmpty(), { if (it) pages.go(Route.Setting(page)) else stopping = true }, Modifier.semantics { contentDescription = title }, enabled = !work.busy)
  }
  if (work.problem != null) Block { ProblemNote(work.problem) }
  if (stopping) StopRecognising(told, work) { stopping = false }
}

// ---- the short ones ---------------------------------------------------------------------

@Composable
private fun LanguagePage() {
  val session = LocalSession.current
  val platform = LocalPlatform.current
  val work = rememberWork()
  var look by LocalLook.current
  Page(SettingsPage.Language.title) {
    Section(t("Appearance"), t("On this device.")) {
      OneOf(listOf(Look.Device to t("Automatic"), Look.Light to t("Light"), Look.Dark to t("Dark")), look, {
        look = it
        platform.keep("look", it.name)
      })
    }
    ProblemNote(work.problem)
    Group(t("Language"), t("On every device, and in alerts.")) {
      LANGUAGES.forEach { (language, name) ->
        ChoiceLine(name, language == session.snapshot.language, { work.start { session.take(session.api.speak(language)) } }, enabled = !work.busy)
      }
    }
  }
}

@Composable
private fun HeartbeatPage() {
  val session = LocalSession.current
  val saved = session.snapshot.heartbeat
  var address by remember(saved) { mutableStateOf(saved?.url.orEmpty()) }
  val work = rememberWork()
  val changed = address.isNotBlank() && address != saved?.url
  val save = { work.start { session.take(session.api.saveHeartbeat(address.trim())) } }
  Unsaved(changed)
  Page(SettingsPage.Heartbeat.title) {
    Quiet(t("A computer that is off cannot report that. A service such as Healthchecks.io or Uptime Kuma can: while AI Detector is watching, it calls that service every minute. When the calls stop, the service warns you."))
    Section(null) {
      Field(
        t("Address to call"), address, { address = it }, example = "https://hc-ping.com/…", keyboard = KeyboardType.Uri,
        help = t("The service gives you this address."), onDone = { if (changed) save() },
      )
      ProblemNote(work.problem)
      Buttons {
        MainButton(t("Save"), save, busy = work.busy, enabled = changed)
        if (saved != null) QuietButton(t("Turn off"), { work.start { session.take(session.api.removeHeartbeat()) } }, enabled = !work.busy)
      }
    }
  }
}

@Composable
private fun BackupPage() {
  val session = LocalSession.current
  val (api, platform) = session.api to LocalPlatform.current
  val saving = rememberWork()
  Page(SettingsPage.Backup.title) {
    Section(t("Save the settings"), t("Cameras, what to look for, alerts and all other settings, in one file. It does not hold recordings and names.")) {
      Note(t("It holds the passwords of the cameras, so do not share it."))
      ProblemNote(saving.problem)
      MainButton(t("Save a backup"), {
        saving.start { platform.save(api, api.backup, "ai-detector-settings-${today()}.zip") }
      }, icon = Icons.Save, busy = saving.busy)
    }
    Section(t("Restore a backup"), t("The settings are replaced by those in the file. Recordings and names are kept.")) { RestoreButton() }
  }
}

/** Takes the settings from a file, and asks first when there are any that this replaces. */
@Composable
fun RestoreButton(quiet: Boolean = false, onRestored: () -> Unit = {}) {
  val session = LocalSession.current
  val platform = LocalPlatform.current
  val work = rememberWork()
  var backup by remember { mutableStateOf<ByteArray?>(null) }
  fun restore(file: ByteArray) = work.start {
    session.take(session.api.restore(file))
    onRestored()
  }
  val pick = {
    work.start {
      platform.pick("zip", "json")?.let { file ->
        if (session.snapshot.cameras.isEmpty()) {
          session.take(session.api.restore(file))
          onRestored()
        } else {
          backup = file
        }
      }
    }
  }
  ProblemNote(work.problem)
  if (quiet) QuietButton(t("Restore a backup"), pick, icon = Icons.Backup, busy = work.busy)
  else SideButton(t("Choose a file"), pick, icon = Icons.Upload, busy = work.busy)
  backup?.let { file ->
    Ask(
      t("Restore this backup?"), t("It replaces all current settings."), t("Restore"),
      onYes = {
        backup = null
        restore(file)
      },
      onNo = { backup = null },
    )
  }
}

@Composable
private fun AboutPage() {
  val session = LocalSession.current
  val platform = LocalPlatform.current
  val elsewhere = LocalElsewhere.current
  Page(SettingsPage.About.title) {
    Group {
      Line(t("Version"), icon = Icons.Info) {
        Quiet(if (session.access.preview) t("{version} (preview)", "version" to session.access.version) else session.access.version)
      }
      @Composable
      fun Out(title: String, detail: String, icon: ImageVector, address: String) =
        Line(title, detail, icon, onClick = { platform.open(address) }) { Glyph(Icons.Link) }
      Out(t("Questions and help"), t("On GitHub, where AI Detector is developed."), Icons.Text, SITE)
      Out(t("Licence"), "GNU AGPL 3.0", Icons.Log, "$SITE/blob/main/LICENSE")
    }
    if (elsewhere != null) Block {
      Quiet(t("This app shows AI Detector on one computer."))
      SideButton(t("Connect to another computer"), elsewhere)
    }
  }
}

/** What nothing is left of, as somebody else removed it. */
@Composable
fun GonePage(text: String) = Page(t("Settings")) { Note(text, Tone.Warning) }
