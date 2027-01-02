// Something that was recorded, where the camera is seen live otherwise, with those before and after it
// a swipe or an arrow key away.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.focusable
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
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
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.input.key.Key
import androidx.compose.ui.input.key.KeyEventType
import androidx.compose.ui.input.key.key
import androidx.compose.ui.input.key.onKeyEvent
import androidx.compose.ui.input.key.type
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.LocalPages
import com.eschouten.aidetector.Route
import com.eschouten.aidetector.View
import com.eschouten.aidetector.api.Recorded
import com.eschouten.aidetector.api.Recording
import com.eschouten.aidetector.api.Stage
import com.eschouten.aidetector.app.Listed
import com.eschouten.aidetector.texts.capital
import com.eschouten.aidetector.texts.moment
import com.eschouten.aidetector.texts.percent
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.Ask
import com.eschouten.aidetector.ui.Chips
import com.eschouten.aidetector.ui.Clip
import com.eschouten.aidetector.ui.Head
import com.eschouten.aidetector.ui.IconAction
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.LocalPlatform
import com.eschouten.aidetector.ui.LocalRoom
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.MoreMenu
import com.eschouten.aidetector.ui.NameTag
import com.eschouten.aidetector.ui.Note
import com.eschouten.aidetector.ui.Picture
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.QuietButton
import com.eschouten.aidetector.ui.Show
import com.eschouten.aidetector.ui.Space
import com.eschouten.aidetector.ui.Tone
import com.eschouten.aidetector.ui.large
import com.eschouten.aidetector.ui.loaded
import com.eschouten.aidetector.ui.margin
import com.eschouten.aidetector.ui.rememberWork

/** The recording with this ID, as one of those that are [listed], with what comes [below] it. */
@Composable
fun MomentView(id: String, listed: Listed, below: @Composable (Dp) -> Unit) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val recording = loaded("recording/$id", session.revisions?.recordings) { session.api.recording(id) }
  val (newer, older) = listed.beside(id, -1) to listed.beside(id, 1)
  LaunchedEffect(older) { if (older == null || older == listed.items?.lastOrNull()) listed.more() }
  fun go(to: Recording?) {
    if (to != null) pages.go(Route.Site(View.Moment(to.id)))
  }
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
  Column(keys.swiped({ go(older) }, { go(newer) }), Arrangement.spacedBy(18.dp)) {
    recording.Show(Modifier.padding(horizontal = margin)) { shown ->
      val camera = session.snapshot.camera(shown.camera)
      Head(session.snapshot.called(shown, categoryNames()), listOfNotNull(camera?.name, capital(moment(shown.start))).joinToString(" · ")) {
        // A phone has a swipe for that.
        if (!LocalRoom.current.phone) {
          IconAction(Icons.Previous, t("Newer recording"), { go(newer) }, enabled = newer != null)
          IconAction(Icons.Next, t("Older recording"), { go(older) }, enabled = older != null)
        }
        Menu(shown) { (older ?: newer)?.let(::go) ?: pages.back() }
      }
      Viewer({
        val picture = shown.picture?.let { session.api.media(shown, it) }
        // A player that is made for one clip does not show the end of another.
        key(id) {
          when (val clip = shown.clip) {
            null -> Picture(picture, null, large(), ContentScale.FillWidth)
            else -> Clip(session.api.media(shown, clip), picture, Modifier.fillMaxWidth())
          }
        }
      }, {
        Present(shown)
        Judging(shown) { reviewed ->
          recording.value = reviewed
          listed.take(reviewed)
          // Who goes through what was not checked goes on to the next one.
          if (listed.filter.stage == Stage.Unchecked && reviewed.stage != Stage.Unchecked) go(older ?: newer)
        }
        shown.validationError?.let { Note(it, Tone.Warning, title = t("The AI could not check it")) }
        if (camera != null) QuietButton(t("Watch live"), { pages.go(Route.Site(View.Camera(camera.id))) }, icon = Icons.Live)
      }, below)
    }
  }
}

@Composable
private fun Menu(recording: Recording, onRemoved: () -> Unit) {
  val api = LocalSession.current.api
  val platform = LocalPlatform.current
  val work = rememberWork()
  var removing by remember(recording.id) { mutableStateOf(false) }
  fun save(file: String) = work.start { platform.save(api, api.media(recording, file), file) }
  MoreMenu(
    *listOfNotNull(
      recording.clip?.let { t("Save the clip") to { save(it) } },
      recording.picture?.let { t("Save the picture") to { save(it) } },
      t("Remove") to { removing = true },
    ).toTypedArray(),
  )
  if (removing) Ask(
    t("Remove this recording?"), t("Its clip and pictures are deleted permanently."), t("Remove"),
    onYes = {
      work.start {
        api.removeRecording(recording.id)
        removing = false
        onRemoved()
      }
    },
    onNo = { removing = false },
    busy = work.busy,
  )
  if (work.problem != null) Box { ProblemNote(work.problem) }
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

/** Who is in it: each leads to their own page, or asks who that is. */
@Composable
private fun Present(recording: Recording) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val kind = recording.kind
  var naming by remember { mutableStateOf<Recorded?>(null) }
  session.snapshot.kind(kind)?.takeIf { recording.individualsError != null }?.let {
    Quiet(t("No {many} could be recognised in this recording.", "many" to it.many))
  }
  if (kind != null && !recording.individuals.isNullOrEmpty()) Chips {
    val size = MaterialTheme.typography.titleLarge.fontSize
    recording.individuals.forEach { one ->
      val name = one.name
      if (name != null) NameTag(name, size, sure = true) { pages.go(Route.One(kind, name)) }
      else if (one.names.isEmpty()) Nameless(session.api.picture(kind, one.sighting)) { naming = one }
      else NameTag(one.names.joinToString(" / "), size, sure = false) { naming = one }
    }
  }
  naming?.let { NamingSheet(kind!!, it) { naming = null } }
}

/** One of whom only this picture is known: it tells them apart when there are more of them. */
@Composable
private fun Nameless(picture: String, onClick: () -> Unit) = Surface(onClick, shape = MaterialTheme.shapes.medium, color = MaterialTheme.colorScheme.secondaryContainer) {
  Row(Modifier.padding(end = Space.l), Arrangement.spacedBy(Space.m), Alignment.CenterVertically) {
    Picture(picture, null, Modifier.size(56.dp))
    Text(t("Who is this?"), style = MaterialTheme.typography.labelLarge)
  }
}

/** Asks whether the detector was right. The same button again takes the answer back. */
@Composable
private fun Judging(recording: Recording, onReviewed: (Recording) -> Unit) {
  val api = LocalSession.current.api
  val work = rememberWork()
  val own = recording.review?.validated
  Text(t("Is this right?"), Modifier.padding(top = Space.xs).semantics { heading() }, style = MaterialTheme.typography.titleMedium)
  Verdict(recording.stage.right, work.busy) { right -> work.start { onReviewed(api.review(recording.id, right.takeIf { own != right })) } }
  val sure = t("The detector was {percent} sure", "percent" to percent(recording.confidence))
  Quiet(listOfNotNull(judge(recording), sure).joinToString(" · "))
  if (own != null) QuietButton(t("Withdraw the review"), { work.start { onReviewed(api.review(recording.id, null)) } }, icon = Icons.Undo, enabled = !work.busy)
  ProblemNote(work.problem)
}
