// How watching goes, wherever the app says it.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import com.eschouten.aidetector.LocalPages
import com.eschouten.aidetector.Route
import com.eschouten.aidetector.SettingsPage
import com.eschouten.aidetector.SetupStep
import com.eschouten.aidetector.View
import com.eschouten.aidetector.api.Camera
import com.eschouten.aidetector.api.CameraStatus
import com.eschouten.aidetector.api.Problem
import com.eschouten.aidetector.api.Snapshot
import com.eschouten.aidetector.api.Status
import com.eschouten.aidetector.app.Session
import com.eschouten.aidetector.texts.ago
import com.eschouten.aidetector.texts.bytes
import com.eschouten.aidetector.texts.clock
import com.eschouten.aidetector.texts.counted
import com.eschouten.aidetector.texts.here
import com.eschouten.aidetector.texts.notice
import com.eschouten.aidetector.texts.offline
import com.eschouten.aidetector.texts.step
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.texts.words
import com.eschouten.aidetector.ui.Buttons
import com.eschouten.aidetector.ui.Dot
import com.eschouten.aidetector.ui.Group
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.Line
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.MainButton
import com.eschouten.aidetector.ui.Note
import com.eschouten.aidetector.ui.Over
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.QuietButton
import com.eschouten.aidetector.ui.SideButton
import com.eschouten.aidetector.ui.Space
import com.eschouten.aidetector.ui.Tone
import com.eschouten.aidetector.ui.rememberWork

/** How many cameras are watched now. */
val Status.watched get() = cameras.count { it.state == CameraStatus.State.Watched }

/** In two words, in a sentence, and what a person can do about it. */
data class Health(val tone: Tone, val title: String, val detail: String, val next: Next? = null) {
  enum class Next { Choose, Start, Retry, Pause }

  /** Something may happen that nobody hears of. */
  val alarming get() = tone == Tone.Warning || tone == Tone.Bad
}

val Session.health: Health get() = if (reachable) health(status, snapshot)
else Health(Tone.Warning, t("No connection"), words(Problem(Problem.NO_CONNECTION)))

fun health(status: Status, snapshot: Snapshot): Health {
  val trouble = status.trouble?.let(::words)
  val again = status.againAt?.let { " " + t("It tries again at {time}.", "time" to clock(it.here().time)) }.orEmpty()
  return when {
    snapshot.detectors.isEmpty() -> Health(Tone.Quiet, t("Only live"), t("Choose what to look for, and it is recorded when it happens."), Health.Next.Choose)
    status.state == Status.State.Stopping -> Health(Tone.Quiet, t("Pausing…"), t("What was seen last is being saved."))
    status.on && trouble != null && (status.failing || status.state == Status.State.Failed) ->
      Health(Tone.Bad, t("Not watching"), trouble + again, if (status.againAt == null) Health.Next.Pause else Health.Next.Retry)
    !status.on -> Health(Tone.Warning, t("Paused"), trouble ?: t("Nothing is recorded, and nobody gets an alert."), Health.Next.Start)
    else -> when (status.state) {
      Status.State.Connecting -> Health(Tone.Quiet, t("Connecting…"), t("Waiting for the first pictures of the cameras."), Health.Next.Pause)
      Status.State.Watching -> {
        Health(Tone.Good, t("Watching"), counted(status.watched, "{count} camera", "{count} cameras"), Health.Next.Pause)
      }
      Status.State.Degraded -> {
        val concerns = concerns(status, snapshot)
        Health(Tone.Warning, t("Not everything works"), concerns.firstOrNull()?.text ?: t("Not everything works as it should."), Health.Next.Pause)
      }
      else -> Health(Tone.Quiet, t("Getting ready…"), step(status.preparing?.step.orEmpty()), Health.Next.Pause)
    }
  }
}

/** Something that does not go well while it watches, and the page to do something about it. */
data class Concern(val text: String, val solve: Route, val camera: String? = null)

fun concerns(status: Status, snapshot: Snapshot): List<Concern> = buildList {
  fun name(detector: String) = snapshot.detector(detector)?.let(snapshot::called) ?: detector
  status.cameras.forEach { camera ->
    val name = snapshot.camera(camera.id)?.name ?: return@forEach
    if (camera.state == CameraStatus.State.Offline) add(Concern("$name: ${offline(camera.offline)}", Route.Site(View.Camera(camera.id)), camera.id))
    if (camera.notRecording.isNotEmpty()) {
      add(Concern(t("Recordings of {camera} cannot be saved.", "camera" to name), Route.Setting(SettingsPage.Storage), camera.id))
    }
    camera.behind?.let {
      val text = if (it.waiting) t("{detector} is waiting for an AI or an alert, and misses pictures of {camera}.", "detector" to name(it.detector), "camera" to name)
      else t("{detector} is too slow for {camera}. Choose a lighter variant.", "detector" to name(it.detector), "camera" to name)
      add(Concern(text, Route.Setting(SettingsPage.Detectors), camera.id))
    }
  }
  status.undelivered.forEach {
    if (it.to == "ai") add(Concern(t("The AI did not check what {detector} found.", "detector" to name(it.detector)), Route.Setting(SettingsPage.Ai)))
    else add(Concern(t("The last alert of {detector} did not arrive.", "detector" to name(it.detector)), Route.Setting(SettingsPage.Alerts)))
  }
  // Who lets nobody in asks for something else than who is not there.
  status.outOfReach.groupBy { it.refused }.forEach { (refused, gone) ->
    val names = gone.mapNotNull { it.name }
    val what = when {
      names.isNotEmpty() -> t("Agrigate cannot connect to {names}.", "names" to names.joinToString())
      refused -> t("Agrigate refuses the token.")
      else -> t("Agrigate does not answer at {address}.", "address" to hostOf(snapshot.agrigate?.url.orEmpty()))
    }
    val then = if (refused && names.isNotEmpty()) t("The login is not accepted. Change it in Agrigate.") else t("Names and data may be missing or out of date.")
    add(Concern("$what $then", Route.Setting(SettingsPage.Agrigate)))
  }
  status.storageLow?.let {
    add(Concern(t("The disk is almost full: there is {size} left for recordings.", "size" to bytes(it)), Route.Setting(SettingsPage.Storage)))
  }
}

/** One camera, in a word or two. */
fun health(camera: Camera, status: Status): Pair<Tone, String> {
  val its = status.camera(camera.id)
  return when {
    camera.detectors.isEmpty() -> Tone.Quiet to t("Only live")
    !status.on -> Tone.Quiet to t("Paused")
    status.state == Status.State.Failed || status.failing -> Tone.Bad to t("Not watching")
    its == null || its.state == CameraStatus.State.Unwatched -> Tone.Quiet to t("Getting ready…")
    its.state == CameraStatus.State.Connecting -> Tone.Quiet to t("Connecting…")
    its.state == CameraStatus.State.Offline -> Tone.Bad to t("Offline")
    its.notRecording.isNotEmpty() -> Tone.Bad to t("Does not record")
    its.behind != null -> Tone.Warning to t("Too slow")
    else -> Tone.Good to t("Watching")
  }
}

/** Switches watching on or off, or whatever else is next. */
@Composable
private fun NextButton(next: Health.Next?) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val work = rememberWork()
  val start = { work.start { session.take(session.api.start()) } }
  when (next) {
    Health.Next.Choose -> MainButton(t("Choose what to look for"), { pages.go(Route.Setup(SetupStep.Tasks)) })
    Health.Next.Start -> MainButton(t("Start watching"), start, icon = Icons.Play, busy = work.busy)
    Health.Next.Retry -> MainButton(t("Try now"), start, icon = Icons.Refresh, busy = work.busy)
    Health.Next.Pause -> SideButton(t("Pause"), { work.start { session.take(session.api.stop()) } }, icon = Icons.Pause, busy = work.busy)
    null -> {}
  }
  ProblemNote(work.problem)
}

/** Says on the page itself that nobody would hear of it when something happens, or else what a person
 *  can do to have it watch faster. */
@Composable
fun AlarmingNote(modifier: Modifier = Modifier, onMore: () -> Unit) {
  val session = LocalSession.current
  val health = session.health
  if (health.alarming || health.next == Health.Next.Choose) {
    Note(health.detail, health.tone, modifier, health.title) {
      if (health.next != Health.Next.Pause) NextButton(health.next)
      if (health.next != Health.Next.Choose) QuietButton(t("More about this"), onMore)
    }
  } else if (session.status.notice == Status.OLD_DRIVER) Note(notice(Status.OLD_DRIVER), modifier = modifier)
}

/** All there is to say of it. */
@Composable
fun MonitoringSheet(onClose: () -> Unit) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val (status, snapshot) = session.status to session.snapshot
  val health = session.health
  fun go(route: Route) {
    onClose()
    pages.go(route)
  }
  Over(health.title, onClose) {
    Row(horizontalArrangement = Arrangement.spacedBy(Space.m)) {
      Dot(health.tone, Modifier.padding(top = Space.s))
      Text(health.detail, style = MaterialTheme.typography.bodyMedium)
    }
    Buttons { NextButton(health.next) }
    val concerns = concerns(status, snapshot)
    if (concerns.isNotEmpty()) Group(t("What needs attention")) {
      concerns.forEach { Line(it.text, icon = Icons.Warning, tone = Tone.Warning, onClick = { go(it.solve) }) }
    }
    if (snapshot.cameras.isNotEmpty()) Group(t("Cameras")) {
      snapshot.cameras.forEach { camera ->
        val (tone, words) = health(camera, status)
        val seen = status.camera(camera.id)?.seen?.takeIf { tone != Tone.Good }
        val last = seen?.let { t("Last picture {time}", "time" to ago(it)) }
        Line(camera.name, last, onClick = { go(Route.Site(View.Camera(camera.id))) }) {
          Text(words, color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall)
          Dot(tone)
        }
      }
    }
    if (status.engines.isNotEmpty()) Group(t("What it runs on"), status.notice?.let(::notice)) {
      status.engines.forEach { (detector, engine) -> Line(snapshot.detector(detector)?.let(snapshot::called) ?: detector, engine, Icons.Detector) }
    }
    Column(verticalArrangement = Arrangement.spacedBy(Space.xs)) {
      Quiet(t("Watching continues when you close the app, and after the computer restarts."))
      if (snapshot.cameras.isNotEmpty()) QuietButton(t("The last days"), { go(Route.Days) }, icon = Icons.Time)
      QuietButton(t("Events (log)"), { go(Route.Setting(SettingsPage.Log)) }, icon = Icons.Log)
    }
  }
}
