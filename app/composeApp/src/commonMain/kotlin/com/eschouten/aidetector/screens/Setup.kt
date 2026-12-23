// The first time: cameras, what to look for, and who hears of it. Everything can be changed later.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.Editable
import com.eschouten.aidetector.LocalPages
import com.eschouten.aidetector.Route
import com.eschouten.aidetector.SetupStep
import com.eschouten.aidetector.api.Kind
import com.eschouten.aidetector.api.Status
import com.eschouten.aidetector.api.Task
import com.eschouten.aidetector.api.TaskChoice
import com.eschouten.aidetector.texts.LANGUAGES
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.texts.words
import com.eschouten.aidetector.ui.Block
import com.eschouten.aidetector.ui.Buttons
import com.eschouten.aidetector.ui.Card
import com.eschouten.aidetector.ui.Chips
import com.eschouten.aidetector.ui.Glyph
import com.eschouten.aidetector.ui.Group
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.Line
import com.eschouten.aidetector.ui.LivePicture
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.MainButton
import com.eschouten.aidetector.ui.Note
import com.eschouten.aidetector.ui.Over
import com.eschouten.aidetector.ui.Pick
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.QuietButton
import com.eschouten.aidetector.ui.SideButton
import com.eschouten.aidetector.ui.Space
import com.eschouten.aidetector.ui.Tone
import com.eschouten.aidetector.ui.margin
import com.eschouten.aidetector.ui.rememberWork

@Composable
fun SetupPage(step: SetupStep) = when (step) {
  SetupStep.Cameras -> CamerasStep()
  SetupStep.Tasks -> TasksStep()
  SetupStep.Alerts -> AlertsStep()
}

/** One of the steps, with how far along it is, and the way on at the bottom. */
@Composable
private fun StepPage(step: SetupStep, title: String, about: String, buttons: @Composable () -> Unit, content: @Composable ColumnScope.() -> Unit) =
  Column(Modifier.fillMaxSize().imePadding(), horizontalAlignment = Alignment.CenterHorizontally) {
    val session = LocalSession.current
    Box(Modifier.weight(1f).fillMaxWidth().verticalScroll(rememberScrollState()), Alignment.TopCenter) {
      Column(Modifier.widthIn(max = 760.dp).fillMaxWidth().padding(horizontal = margin, vertical = Space.xl), Arrangement.spacedBy(Space.xl)) {
        Row(horizontalArrangement = Arrangement.spacedBy(Space.xs), verticalAlignment = Alignment.CenterVertically) {
          SetupStep.entries.forEach {
            val color = if (it <= step) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.outlineVariant
            Box(Modifier.weight(1f).height(4.dp).clip(CircleShape).background(color))
          }
        }
        Column(verticalArrangement = Arrangement.spacedBy(Space.s)) {
          Text(title, Modifier.semantics { heading() }, style = MaterialTheme.typography.headlineMedium)
          Quiet(about)
        }
        if (step == SetupStep.Cameras) {
          val choosing = rememberWork()
          Pick(t("Language"), LANGUAGES.toList(), session.snapshot.language, { language ->
            choosing.start { session.take(session.api.speak(language)) }
          }, icon = Icons.Language)
          ProblemNote(choosing.problem)
        }
        content()
      }
    }
    Box(Modifier.fillMaxWidth().background(MaterialTheme.colorScheme.surfaceContainer), Alignment.Center) {
      Box(Modifier.widthIn(max = 760.dp).fillMaxWidth().padding(horizontal = margin, vertical = Space.m)) { buttons() }
    }
  }

@Composable
private fun CamerasStep() {
  val pages = LocalPages.current
  val cameras = LocalSession.current.snapshot.cameras
  var adding by remember { mutableStateOf(cameras.isEmpty()) }
  StepPage(
    SetupStep.Cameras,
    if (cameras.isEmpty()) t("Welcome. Which cameras are there?") else t("Your cameras"),
    t("AI Detector watches with the cameras that you have. Their pictures stay on this computer."),
    buttons = {
      Buttons {
        MainButton(t("Next"), { pages.reset(Route.Setup(SetupStep.Tasks)) }, enabled = cameras.isNotEmpty())
        if (cameras.isEmpty()) RestoreButton(quiet = true) { pages.reset(Route.Live) }
      }
    },
  ) {
    if (cameras.isNotEmpty()) Group {
      cameras.forEach { Line(it.name, hostOf(it.source), Icons.Live) { Glyph(Icons.Check, Tone.Good) } }
      if (!adding) Line(t("Add cameras"), icon = Icons.Add, onClick = { adding = true })
    }
    if (adding) NewCameras { adding = false }
  }
}

/** What a task is called: as its preset, or recognising the kind. */
@Composable
private fun Task.title(): String {
  val snapshot = LocalSession.current.snapshot
  return if (recognises) t("Recognise {many}", "many" to snapshot.kind(kind)?.many.orEmpty()) else snapshot.preset(preset)?.name ?: preset
}

@Composable
private fun TasksStep() {
  val session = LocalSession.current
  val snapshot = session.snapshot
  val pages = LocalPages.current
  val work = rememberWork()
  var chosen by remember { mutableStateOf(snapshot.tasks.map { it.cameras.toSet() }) }
  StepPage(
    SetupStep.Tasks,
    t("What should it look for?"),
    t("When it happens, it is recorded and you get an alert. A camera without a choice only shows live."),
    buttons = {
      Buttons {
        MainButton(t("Next"), {
          work.start {
            val choices = snapshot.tasks.zip(chosen) { task, cameras -> TaskChoice(task.preset, task.recognises, cameras.toList()) }
            session.take(session.api.choose(choices))
            pages.reset(Route.Setup(SetupStep.Alerts))
          }
        }, busy = work.busy)
        QuietButton(t("Back"), { pages.reset(Route.Setup(SetupStep.Cameras)) }, enabled = !work.busy)
      }
    },
  ) {
    snapshot.trouble?.let { Note(words(it), Tone.Warning) }
    ProblemNote(work.problem)
    snapshot.cameras.forEach { camera ->
      Card {
        LivePicture(camera, Modifier.fillMaxWidth())
        Block {
          Text(camera.name, style = MaterialTheme.typography.titleMedium)
          Chips {
            snapshot.tasks.forEachIndexed { index, task ->
              val on = camera.id in chosen[index]
              FilterChip(
                on,
                { chosen = chosen.mapIndexed { at, cameras -> if (at != index) cameras else if (on) cameras - camera.id else cameras + camera.id } },
                { Text(task.title()) },
                leadingIcon = if (on) ({ Icon(Icons.Check, null) }) else null,
              )
            }
          }
        }
      }
    }
    Quiet(t("There is more to choose from in the settings, such as a part of the picture, or the load on the computer."))
  }
}

@Composable
private fun AlertsStep() {
  val session = LocalSession.current
  val snapshot = session.snapshot
  val pages = LocalPages.current
  val work = rememberWork()
  var connecting by remember { mutableStateOf<Editable?>(null) }
  var naming by remember { mutableStateOf<Kind?>(null) }
  val telling = snapshot.telling.map { it.id }
  val status = session.status
  val looks = snapshot.detectors.isNotEmpty()
  // Whoever started it here wants to see it.
  var started by remember { mutableStateOf(false) }
  LaunchedEffect(started, status.state) { if (started && status.state == Status.State.Watching) pages.reset(Route.Live) }
  StepPage(
    SetupStep.Alerts,
    if (telling.isEmpty()) t("Ready to start") else t("Who gets the alerts?"),
    if (telling.isEmpty()) t("Everything can be changed later in the settings.") else t("With the clip, so that you see at once what is going on. Without alerts, recordings are only in this app."),
    buttons = {
      Buttons {
        when {
          !looks -> MainButton(t("Watch live"), { pages.reset(Route.Live) }, icon = Icons.Live)
          status.on -> MainButton(t("Go to the cameras"), { pages.reset(Route.Live) }, icon = Icons.Live)
          else -> MainButton(t("Start watching"), {
            work.start {
              session.take(session.api.start())
              started = true
            }
          }, icon = Icons.Play, busy = work.busy)
        }
        QuietButton(t("Back"), { pages.reset(Route.Setup(SetupStep.Tasks)) }, enabled = !work.busy)
      }
    },
  ) {
    if (telling.isNotEmpty()) {
      Group {
        snapshot.recipients.forEach { Line(it.name, "Telegram", Icons.Telegram) { Glyph(Icons.Check, Tone.Good) } }
        Line(
          if (snapshot.recipients.isEmpty()) t("Connect Telegram") else t("Connect another phone or group"),
          t("Messages with the clip"), Icons.Telegram, onClick = { connecting = Editable.Chat },
        ) { Glyph(Icons.Add) }
        if (snapshot.alarm != null) Line(t("Phone alarm"), t("Rings loudly, also at night"), Icons.Alarm) { Glyph(Icons.Check, Tone.Good) }
        else Line(t("Set up a phone alarm"), t("Rings loudly, also at night"), Icons.Alarm, onClick = { connecting = Editable.Alarm }) { Glyph(Icons.Add) }
      }
      val asks = snapshot.telling.any { it.asks }
      if (asks) Group {
        snapshot.connections.forEach { Line(it.title, t("Checks first whether something is going on"), Icons.Ai) { Glyph(Icons.Check, Tone.Good) } }
        if (snapshot.connections.isEmpty()) Line(
          t("Connect an AI service"), t("Checks first whether something is going on"), Icons.Ai, onClick = { connecting = Editable.Ai },
        ) { Glyph(Icons.Add) }
      }
    }
    // It saves giving each of them a name by hand.
    val named = snapshot.kinds.filter { it.agrigate && it.recognition != null }
    if (named.isNotEmpty()) Group {
      named.forEach { kind ->
        Line(if (snapshot.agrigate == null) t("Connect Agrigate") else "Agrigate", aboutAgrigate(kind), Icons.Agrigate, onClick = { naming = kind }) {
          if (snapshot.agrigate == null) Glyph(Icons.Add) else Glyph(Icons.Check, Tone.Good)
        }
      }
    }
    ProblemNote(work.problem)
    if (status.on) session.health.let { Note(it.detail, it.tone, title = it.title) }
  }
  naming?.let { kind -> Over(t("Recognise {many}", "many" to kind.many), { naming = null }, width = 760.dp) { AgrigateParts(kind) } }
  val close = { connecting = null }
  when (connecting) {
    Editable.Chat -> Over(t("Connect Telegram"), close) { NewChat(alertedBy = telling) { close() } }
    Editable.Alarm -> Over(t("Set up a phone alarm"), close) { NewAlarm(rungBy = telling, close) }
    Editable.Ai -> Over(t("Connect an AI service"), close) { AiForm(null) { close() } }
    else -> {}
  }
}
