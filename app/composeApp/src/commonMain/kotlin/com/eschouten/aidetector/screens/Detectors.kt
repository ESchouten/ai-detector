// What is looked for: which detectors there are, and making or changing one.
package com.eschouten.aidetector.screens

import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import com.eschouten.aidetector.Editable
import com.eschouten.aidetector.LocalPages
import com.eschouten.aidetector.Route
import com.eschouten.aidetector.SettingsPage
import com.eschouten.aidetector.Unsaved
import com.eschouten.aidetector.api.Detector
import com.eschouten.aidetector.api.DetectorChange
import com.eschouten.aidetector.api.DetectorPreset
import com.eschouten.aidetector.api.LookedFor
import com.eschouten.aidetector.api.Mode
import com.eschouten.aidetector.api.PresetChoice
import com.eschouten.aidetector.api.Watched
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.texts.words
import com.eschouten.aidetector.ui.AskedButton
import com.eschouten.aidetector.ui.Buttons
import com.eschouten.aidetector.ui.CheckLine
import com.eschouten.aidetector.ui.ChoiceLine
import com.eschouten.aidetector.ui.Empty
import com.eschouten.aidetector.ui.Field
import com.eschouten.aidetector.ui.Glyph
import com.eschouten.aidetector.ui.Group
import com.eschouten.aidetector.ui.IconAction
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.Line
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.MainButton
import com.eschouten.aidetector.ui.Note
import com.eschouten.aidetector.ui.OneOf
import com.eschouten.aidetector.ui.Over
import com.eschouten.aidetector.ui.Page
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.Section
import com.eschouten.aidetector.ui.SwitchLine
import com.eschouten.aidetector.ui.Tone
import com.eschouten.aidetector.ui.rememberWork

@Composable
fun DetectorsPage() {
  val snapshot = LocalSession.current.snapshot
  val pages = LocalPages.current
  val add = { pages.go(Route.Edit(Editable.Detector)) }
  val detectors = snapshot.detectors.filterNot { it.brought }
  Page(SettingsPage.Detectors.title, actions = { IconAction(Icons.Add, t("Add something to look for"), add) }) {
    snapshot.trouble?.let { Note(words(it), Tone.Warning) }
    if (detectors.isEmpty()) Empty(Icons.Detector, t("Nothing is looked for yet"), t("Choose what matters to you. When it happens, it is recorded and you get an alert.")) {
      MainButton(t("Add something to look for"), add, icon = Icons.Add)
    } else Group {
      detectors.forEach { detector ->
        val cameras = detector.cameras.keys.mapNotNull(snapshot::cameraName).joinToString()
        Line(detector.name, cameras, Icons.Detector, onClick = { pages.go(Route.Edit(Editable.Detector, detector.id)) })
      }
      Line(t("Add something to look for"), icon = Icons.Add, onClick = add)
    }
  }
}

@Composable
fun DetectorEditor(id: String?) {
  val detector = LocalSession.current.snapshot.detector(id)
  if (id != null && detector == null) GonePage(t("This detector no longer exists.")) else DetectorForm(detector)
}

private const val LIGHTER = "low-power"

/** Another way to do what a preset does, when it has one. */
@Composable
fun ModeChoice(modes: List<Mode>, preset: PresetChoice, onChange: (PresetChoice) -> Unit) {
  val (lighter, others) = modes.partition { it.id == LIGHTER }
  if (modes.isNotEmpty()) {
    val about = lighter.map { t("Lighter is for a computer that cannot keep up. It misses a little more.") } + others.mapNotNull { it.about }
    val all = lighter.map { it.id to t("Lighter") } + (null to t("Standard")) + others.map { it.id to it.name }
    Section(t("Variant"), about.joinToString(" ").ifEmpty { null }) {
      OneOf(all, preset.mode, { onChange(preset.copy(mode = it)) })
    }
  }
  Group {
    SwitchLine(t("Use better models automatically"), preset.autoUpdate, { onChange(preset.copy(autoUpdate = it)) }, t("As soon as a better one is available."))
  }
}

@Composable
private fun DetectorForm(detector: Detector?) {
  val session = LocalSession.current
  val snapshot = session.snapshot
  val pages = LocalPages.current
  val work = rememberWork()
  val opened = remember {
    if (detector != null) DetectorChange(
      detector.name, detector.preset, detector.cameras, detector.recipients, detector.alarm, detector.app, detector.connection, detector.classes.off,
    ) else DetectorChange(
      cameras = snapshot.cameras.singleOrNull()?.let { mapOf(it.id to Watched()) }.orEmpty(),
      recipients = snapshot.recipients.map { it.id },
      alarm = snapshot.alarm != null,
      app = snapshot.phones.isNotEmpty(),
      connection = snapshot.connections.singleOrNull()?.id,
      classesOff = emptySet(),
    )
  }
  var draft by remember { mutableStateOf(opened) }
  Unsaved(draft != opened)
  val preset = snapshot.preset(draft.preset?.id)
  /** What it can look for with another preset begins as it was, or else as the preset has it. */
  fun classes(preset: DetectorPreset?): List<LookedFor> {
    val own = detector?.classes.orEmpty()
    return if (preset?.id == detector?.preset?.id) own else preset?.classes.orEmpty().map { each -> own.find { it.id == each.id } ?: each }
  }
  Page(detector?.name ?: t("Add something to look for")) {
    if (detector != null && draft.preset == null) Note(t("This detector has its own settings. A choice below replaces them."))
    Group(t("What to look for")) {
      snapshot.detectorPresets.forEach { each ->
        ChoiceLine(each.name, each.id == draft.preset?.id, {
          // It is called after what it looks for, as long as nobody named it.
          val named = draft.name.isNotEmpty() && draft.name != preset?.name
          draft = draft.copy(name = if (named) draft.name else each.name, preset = PresetChoice(each.id), classesOff = classes(each).off)
        })
      }
    }
    ClassChoice(classes(preset), draft.classesOff) { draft = draft.copy(classesOff = it) }
    draft.preset?.let { chosen -> ModeChoice(preset?.modes.orEmpty(), chosen) { draft = draft.copy(preset = it) } }
    // With another preset or mode it gets all of its settings anew.
    val same = draft.preset?.copy(autoUpdate = true) == detector?.preset?.copy(autoUpdate = true)
    if (detector != null && detector.changed.isNotEmpty() && same) Group {
      SwitchLine(
        t("Keep changed settings"), !draft.undoChanges, { draft = draft.copy(undoChanges = !it) },
        t("Changed under Settings as text: {settings}. Everything else follows the preset.", "settings" to detector.changed.joinToString()),
      )
    }
    CameraChoice(t("On which cameras."), draft.cameras) { draft = draft.copy(cameras = it) }
    AlertChoice(draft) { draft = it }
    if (preset?.asks ?: (detector?.asks == true)) AiChoice(draft.connection) { draft = draft.copy(connection = it) }
    if (detector != null || draft.preset != null) Field(t("Name"), draft.name, { draft = draft.copy(name = it.take(80)) })
    ProblemNote(work.problem)
    Buttons {
      MainButton(
        t("Save"),
        {
          work.start {
            session.take(session.api.save(draft, detector?.id))
            pages.done()
          }
        },
        busy = work.busy,
        enabled = draft != opened && draft.cameras.isNotEmpty() && (draft.preset != null || detector != null),
      )
      if (detector != null) AskedButton(
        t("Stop looking for this"),
        t("Stop looking for this?"),
        t("{detector} is removed from all cameras. Its recordings are kept.", "detector" to detector.name),
        t("Stop"),
        work,
      ) {
        session.take(session.api.removeDetector(detector.id))
        pages.done()
      }
    }
  }
}

private val List<LookedFor>.off get() = filterNot { it.on }.map { it.id }.toSet()

/** What it records and tells of, where its model knows more than one thing. The last of them stays
 *  on: a detector that looks for nothing is none. */
@Composable
private fun ClassChoice(classes: List<LookedFor>, off: Set<String>, onChange: (Set<String>) -> Unit) {
  if (classes.size > 1) Group(t("What counts"), t("What you turn off is not recorded and gives no alerts.")) {
    val last = classes.singleOrNull { it.id !in off }
    classes.forEach { each -> CheckLine(each.name, each.id !in off, { onChange(if (it) off - each.id else off + each.id) }, enabled = each != last) }
  }
}

/** Who hears of what it finds. */
@Composable
private fun AlertChoice(draft: DetectorChange, onChange: (DetectorChange) -> Unit) {
  val snapshot = LocalSession.current.snapshot
  var connecting by remember { mutableStateOf<Editable?>(null) }
  Group(t("Alerts"), t("Without alerts it only makes recordings.")) {
    if (snapshot.phones.isNotEmpty()) CheckLine(t("In this app"), draft.app, { onChange(draft.copy(app = it)) }, snapshot.phones.joinToString())
    snapshot.recipients.forEach { recipient ->
      CheckLine(recipient.name, recipient.id in draft.recipients, { on ->
        onChange(draft.copy(recipients = if (on) draft.recipients + recipient.id else draft.recipients - recipient.id))
      }, t("On Telegram, with the clip"))
    }
    if (snapshot.alarm != null) CheckLine(t("Phone alarm"), draft.alarm, { onChange(draft.copy(alarm = it)) }, t("Rings loudly, also at night"))
    Line(t("Connect Telegram"), icon = Icons.Telegram, onClick = { connecting = Editable.Chat }) { Glyph(Icons.Add) }
    if (snapshot.alarm == null) Line(t("Set up a phone alarm"), icon = Icons.Alarm, onClick = { connecting = Editable.Alarm }) { Glyph(Icons.Add) }
  }
  val close = { connecting = null }
  when (connecting) {
    // The detector itself is told of them when it is saved.
    Editable.Chat -> Over(t("Connect Telegram"), close) {
      NewChat(alertedBy = null) { id ->
        onChange(draft.copy(recipients = (draft.recipients + id).distinct()))
        close()
      }
    }
    Editable.Alarm -> Over(t("Set up a phone alarm"), close) {
      NewAlarm(rungBy = emptyList()) {
        onChange(draft.copy(alarm = true))
        close()
      }
    }
    else -> {}
  }
}

/** Which AI looks at a recording before anybody hears of it. */
@Composable
private fun AiChoice(connection: String?, onChange: (String?) -> Unit) {
  val snapshot = LocalSession.current.snapshot
  var connecting by remember { mutableStateOf(false) }
  Group(t("Check by an AI"), t("It looks at the pictures first, and holds back an alert when nothing is going on.")) {
    if (snapshot.connections.isNotEmpty()) ChoiceLine(t("No check"), connection == null, { onChange(null) })
    snapshot.connections.forEach { each -> ChoiceLine(each.title, each.id == connection, { onChange(each.id) }) }
    Line(t("Connect an AI service"), icon = Icons.Ai, onClick = { connecting = true }) { Glyph(Icons.Add) }
  }
  if (connecting) Over(t("Connect an AI service"), { connecting = false }) {
    AiForm(null) { id ->
      onChange(id)
      connecting = false
    }
  }
}
