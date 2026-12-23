package com.eschouten.aidetector.screens

import androidx.compose.foundation.focusable
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.input.key.Key
import androidx.compose.ui.input.key.KeyEventType
import androidx.compose.ui.input.key.key
import androidx.compose.ui.input.key.onKeyEvent
import androidx.compose.ui.input.key.type
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.LocalPages
import com.eschouten.aidetector.Route
import com.eschouten.aidetector.api.Filter
import com.eschouten.aidetector.api.Recorded
import com.eschouten.aidetector.api.Recording
import com.eschouten.aidetector.api.Stage
import com.eschouten.aidetector.texts.capital
import com.eschouten.aidetector.texts.moment
import com.eschouten.aidetector.texts.percent
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.Ask
import com.eschouten.aidetector.ui.Card
import com.eschouten.aidetector.ui.Clip
import com.eschouten.aidetector.ui.IconAction
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.LocalPlatform
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.MoreMenu
import com.eschouten.aidetector.ui.Note
import com.eschouten.aidetector.ui.PageFrame
import com.eschouten.aidetector.ui.PageWidth
import com.eschouten.aidetector.ui.Picture
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.QuietButton
import com.eschouten.aidetector.ui.Show
import com.eschouten.aidetector.ui.Space
import com.eschouten.aidetector.ui.Tone
import com.eschouten.aidetector.ui.loaded
import com.eschouten.aidetector.ui.pagePadding
import com.eschouten.aidetector.ui.rememberWork
import com.eschouten.aidetector.ui.shade

/** One recording, with those beside it in the list a swipe or an arrow key away. */
@Composable
fun RecordingPage(id: String) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val filter = pages.open.filterIsInstance<Route.Recordings>().lastOrNull()?.filter ?: Filter()
  val listed = listed(filter)
  val recording = loaded("recording/$id", session.revisions?.recordings) { session.api.recording(id) }
  val names = categoryNames()
  val newer = listed.beside(id, -1)
  val older = listed.beside(id, 1)
  LaunchedEffect(older) { if (older == null || older == listed.items?.lastOrNull()) listed.more() }
  fun go(to: Recording?) {
    if (to != null) pages.go(Route.OneRecording(to.id))
  }

  val now = recording.value
  var removing by remember(id) { mutableStateOf(false) }
  val work = rememberWork()
  val platform = LocalPlatform.current
  fun save(file: String) = work.start { platform.save(session.api, session.api.media(now!!, file), file) }

  val focus = remember { FocusRequester() }
  LaunchedEffect(Unit) { focus.requestFocus() }
  val keys = Modifier.focusRequester(focus).focusable().onKeyEvent {
    val step = when (it.key) {
      Key.DirectionLeft -> newer
      Key.DirectionRight -> older
      else -> null
    }
    if (step != null && it.type == KeyEventType.KeyDown) go(step)
    step != null
  }
  PageFrame(
    now?.let(names::of) ?: t("Recording"),
    keys.swiped({ go(older) }, { go(newer) }),
    now?.let { listOfNotNull(capital(moment(it.start)), session.snapshot.cameraName(it.camera)).joinToString(" · ") },
    actions = {
      if (listed.items != null) {
        IconAction(Icons.Previous, t("Newer recording"), { go(newer) }, enabled = newer != null)
        IconAction(Icons.Next, t("Older recording"), { go(older) }, enabled = older != null)
      }
      if (now != null) MoreMenu(
        *listOfNotNull(
          now.clip?.let { t("Save the clip") to { save(it) } },
          now.picture?.let { t("Save the picture") to { save(it) } },
          t("Remove") to { removing = true },
        ).toTypedArray(),
      )
    },
  ) {
    recording.Show(Modifier.padding(pagePadding())) { shown ->
      Column(
        Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(pagePadding()).widthIn(max = PageWidth.media),
        Arrangement.spacedBy(Space.l),
      ) {
        ProblemNote(work.problem)
        val picture = shown.picture?.let { session.api.media(shown, it) }
        // A player that is made for one clip does not show the end of another.
        key(id) {
          when (val clip = shown.clip) {
            null -> Picture(picture, null, Modifier.fillMaxWidth().clip(MaterialTheme.shapes.large).heightIn(min = 200.dp))
            else -> Clip(session.api.media(shown, clip), picture, Modifier.fillMaxWidth())
          }
        }
        Judging(shown) { reviewed ->
          recording.value = reviewed
          listed.take(reviewed)
          // Who goes through what was not checked goes on to the next one.
          if (filter.stage == Stage.Unchecked && reviewed.stage != Stage.Unchecked) go(older ?: newer)
        }
        Who(shown)
        About(shown)
      }
    }
  }
  if (removing) Ask(
    t("Remove this recording?"), t("Its clip and pictures are deleted permanently."), t("Remove"),
    onYes = {
      work.start {
        val next = older ?: newer
        session.api.removeRecording(id)
        removing = false
        if (next != null) go(next) else pages.back()
      }
    },
    onNo = { removing = false },
    busy = work.busy,
  )
}

/** To the side by a finger, as the pages of a book. */
@Composable
private fun Modifier.swiped(onLeft: () -> Unit, onRight: () -> Unit): Modifier {
  val left by rememberUpdatedState(onLeft)
  val right by rememberUpdatedState(onRight)
  return pointerInput(Unit) {
    var gone = 0f
    detectHorizontalDragGestures(
      onDragStart = { gone = 0f },
      onDragEnd = { if (gone < -64.dp.toPx()) left() else if (gone > 64.dp.toPx()) right() },
    ) { _, more -> gone += more }
  }
}

@Composable
private fun Judging(recording: Recording, onReviewed: (Recording) -> Unit) {
  val api = LocalSession.current.api
  val work = rememberWork()
  val own = recording.review?.validated
  Column(verticalArrangement = Arrangement.spacedBy(Space.s)) {
    Row(horizontalArrangement = Arrangement.spacedBy(Space.s)) {
      listOf(Stage.Right to true, Stage.Wrong to false).forEach { (stage, right) ->
        val its = recording.stage == stage
        FilledTonalButton(
          { work.start { onReviewed(api.review(recording.id, right.takeIf { own != right })) } },
          Modifier.weight(1f).heightIn(min = 52.dp),
          enabled = !work.busy,
          colors = if (its) ButtonDefaults.filledTonalButtonColors(stage.tone.shade.soft, stage.tone.shade.ink) else ButtonDefaults.filledTonalButtonColors(),
        ) {
          val icon = if (right) (if (its) Icons.RightFilled else Icons.Right) else if (its) Icons.WrongFilled else Icons.Wrong
          Icon(icon, null, Modifier.padding(end = Space.s).size(20.dp))
          Text(words(stage))
        }
      }
    }
    val judge = judge(recording)
    val sure = t("The detector was {percent} sure", "percent" to percent(recording.confidence))
    Quiet(listOfNotNull(judge, sure).joinToString(" · "))
    if (own != null) QuietButton(t("Withdraw the review"), { work.start { onReviewed(api.review(recording.id, null)) } }, icon = Icons.Undo, enabled = !work.busy)
    ProblemNote(work.problem)
  }
}

/** Who is in it, each to look at and to say who it is. */
@Composable
private fun Who(recording: Recording) {
  val session = LocalSession.current
  val kind = recording.kind
  var naming by remember { mutableStateOf<Recorded?>(null) }
  session.snapshot.kind(kind)?.takeIf { recording.individualsError != null }?.let {
    Quiet(t("No {many} could be recognised in this recording.", "many" to it.many))
  }
  if (kind != null && !recording.individuals.isNullOrEmpty()) FlowRow(horizontalArrangement = Arrangement.spacedBy(Space.s), verticalArrangement = Arrangement.spacedBy(Space.s)) {
    recording.individuals.forEach { one ->
      Card(onClick = { naming = one }) {
        Row(Modifier.padding(Space.s).padding(end = Space.s), Arrangement.spacedBy(Space.m), Alignment.CenterVertically) {
          Picture(session.api.picture(kind, one.sighting), null, Modifier.size(56.dp).clip(MaterialTheme.shapes.small))
          Text(session.snapshot.called(kind, one) ?: t("Who is this?"), style = MaterialTheme.typography.labelLarge)
        }
      }
    }
  }
  naming?.let { NamingSheet(kind!!, it) { naming = null } }
}

/** What else there is to know, for who wonders why it is here. */
@Composable
private fun About(recording: Recording) {
  val pages = LocalPages.current
  recording.validationError?.let { Note(it, Tone.Warning, title = t("The AI could not check it")) }
  val camera = LocalSession.current.snapshot.camera(recording.camera) ?: return
  QuietButton(t("See {camera} live", "camera" to camera.name), { pages.go(Route.OneCamera(camera.id)) }, icon = Icons.Live)
}
