// Telling individuals apart: on which cameras, and by what.
package com.eschouten.aidetector.screens

import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import com.eschouten.aidetector.Editable
import com.eschouten.aidetector.LocalPages
import com.eschouten.aidetector.Route
import com.eschouten.aidetector.SettingsPage
import com.eschouten.aidetector.Unsaved
import com.eschouten.aidetector.api.Kind
import com.eschouten.aidetector.api.PresetChoice
import com.eschouten.aidetector.api.Recognition
import com.eschouten.aidetector.api.RecognitionChange
import com.eschouten.aidetector.api.Watched
import com.eschouten.aidetector.texts.capital
import com.eschouten.aidetector.texts.counted
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.Ask
import com.eschouten.aidetector.ui.AskedButton
import com.eschouten.aidetector.ui.Block
import com.eschouten.aidetector.ui.Buttons
import com.eschouten.aidetector.ui.CheckLine
import com.eschouten.aidetector.ui.ChoiceLine
import com.eschouten.aidetector.ui.Group
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.LocalPlatform
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.MainButton
import com.eschouten.aidetector.ui.Note
import com.eschouten.aidetector.ui.Page
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.Section
import com.eschouten.aidetector.ui.SideButton
import com.eschouten.aidetector.ui.Tone
import com.eschouten.aidetector.ui.Work
import com.eschouten.aidetector.ui.rememberWork

@Composable
fun RecognisingPage() {
  val snapshot = LocalSession.current.snapshot
  val kinds = snapshot.recognisable
  var chosen by remember { mutableStateOf<String?>(null) }
  val kind = kinds.find { it.id == chosen } ?: kinds.firstOrNull { it.recognition != null } ?: kinds.firstOrNull()
  Page(SettingsPage.Recognising.title) {
    if (kinds.size > 1) Group {
      kinds.forEach { each -> ChoiceLine(each.title, each == kind, { chosen = each.id }, if (each.recognition == null) t("Off") else t("On")) }
    }
    // What is filled in for a kind goes when another one is chosen.
    if (kind != null) key(kind.id) { RecognitionOf(kind) }
  }
}

@Composable
private fun RecognitionOf(kind: Kind) {
  val session = LocalSession.current
  val recognition = kind.recognition
  var own by remember { mutableStateOf(recognition != null && recognition.preset == null) }
  if (recognition == null) Quiet(
    t("You give a name or a number once. From then on it shows in the live picture, in recordings and in alerts."),
  )
  if (own) Note(t("This uses settings of your own."), actions = { SideButton(t("Use a preset"), { own = false }) })
  else RecognitionForm(kind)
  if (recognition != null) {
    recognition.reading?.let { ReadingChoice(kind, recognition, it) }
    val work = rememberWork()
    var stopping by remember { mutableStateOf(false) }
    ProblemNote(work.problem)
    SideButton(t("Stop recognising"), { stopping = true }, busy = work.busy, tone = Tone.Bad)
    if (stopping) StopRecognising(listOf(kind), work) { stopping = false }
  }
  if (kind.kept) Names(kind)
}

/** Asks first, as these get no name any more from then on. */
@Composable
fun StopRecognising(kinds: List<Kind>, work: Work, onAnswer: () -> Unit) {
  val session = LocalSession.current
  Ask(
    t("Stop recognising {many}?", "many" to kinds.joinToString { it.many }),
    t("The names and pictures are kept, for when you turn it on again."),
    t("Stop"),
    onYes = {
      onAnswer()
      work.start { kinds.forEach { session.take(session.api.stopRecognising(it.id)) } }
    },
    onNo = onAnswer,
  )
}

/** Everybody's names and pictures at once, to train a model with or to be rid of. */
@Composable
private fun Names(kind: Kind) {
  val session = LocalSession.current
  val platform = LocalPlatform.current
  val overview = overview(kind.id)
  val work = rememberWork()
  if (overview.value?.individuals.isNullOrEmpty()) return
  Section(t("Names"), counted(overview.value!!.individuals.size, "{count} with a name", "{count} with a name")) {
    ProblemNote(work.problem)
    Buttons {
      SideButton(t("Save all their pictures"), { work.start { platform.save(session.api, session.api.namedPictures, "names.zip") } }, icon = Icons.Save, busy = work.busy)
      AskedButton(
        t("Forget them all"), t("Forget them all?"),
        t("Their names and all their pictures are deleted permanently. Whoever is seen after that starts anew."), t("Forget them all"), work,
      ) {
        session.api.removeIndividual(kind.id, null)
        overview.reload()
      }
    }
  }
}

@Composable
private fun RecognitionForm(kind: Kind) {
  val session = LocalSession.current
  val snapshot = session.snapshot
  val work = rememberWork()
  val presets = snapshot.identityPresets.filter { it.kind == kind.id }
  val brought = snapshot.detectors.find { it.brought && it.kind == kind.id }
  val opened = RecognitionChange(
    kind.recognition?.preset ?: PresetChoice(presets.firstOrNull()?.id ?: return),
    brought?.cameras ?: snapshot.cameras.associate { it.id to Watched() },
  )
  // Once it is saved, what is saved is what is shown.
  var draft by remember(opened.preset, brought) { mutableStateOf(opened) }
  val preset = presets.find { it.id == draft.preset.id }
  val changed = draft != opened || kind.recognition?.preset == null
  Unsaved(draft != opened)
  if (presets.size > 1) Group(t("Preset")) {
    presets.forEach { each -> ChoiceLine(capital(each.id.replace('-', ' ')), each == preset, { draft = draft.copy(preset = PresetChoice(each.id)) }) }
  }
  ModeChoice(preset?.modes.orEmpty(), draft.preset) { draft = draft.copy(preset = it) }
  val watches = preset?.watches != false
  if (watches) CameraChoice(t("Choose cameras that show them well."), draft.cameras.orEmpty()) { draft = draft.copy(cameras = it) }
  ProblemNote(work.problem)
  if (changed) Buttons {
    MainButton(
      if (kind.recognition == null) t("Start recognising") else t("Save"),
      { work.start { session.take(session.api.recognise(if (watches) draft else draft.copy(cameras = null))) } },
      busy = work.busy,
      enabled = !watches || !draft.cameras.isNullOrEmpty(),
    )
  }
}

/** So many pixels wide a picture is at least, for a number in it to be read. */
private const val READABLE = 1280

/** On which cameras a number is read that somebody wears. It is saved as it is tapped. */
@Composable
private fun ReadingChoice(kind: Kind, recognition: Recognition, reading: List<String>) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val work = rememberWork()
  Group(t("Read their numbers"), t("The number they wear gives them their name. It has to be large in the picture: choose cameras that are close by or very sharp.")) {
    session.snapshot.cameras.filter { it.id in recognition.cameras }.forEach { camera ->
      val on = camera.id in reading
      CheckLine(camera.name, on, { work.start { session.take(session.api.readOn(kind.id, if (it) reading + camera.id else reading - camera.id)) } }, enabled = !work.busy)
      val small = session.status.camera(camera.id)?.picture?.takeIf { on && it.substringBefore(' ').toInt() < READABLE }
      if (small != null) Block {
        Note(
          t("This camera gives a picture of {size}, usually too small to read a name or number in. Choose its largest stream.", "size" to small), Tone.Warning,
          actions = { SideButton(t("Change"), { pages.go(Route.Edit(Editable.Camera, camera.id)) }) },
        )
      }
    }
    if (work.problem != null) Block { ProblemNote(work.problem) }
  }
}
