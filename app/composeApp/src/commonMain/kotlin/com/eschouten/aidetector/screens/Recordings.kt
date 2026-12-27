// What was recorded, to look through and to say whether the detector was right.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.lazy.grid.rememberLazyGridState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.DatePickerDialog
import androidx.compose.material3.DateRangePicker
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.InputChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.rememberDateRangePickerState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.LocalPages
import com.eschouten.aidetector.Route
import com.eschouten.aidetector.View
import com.eschouten.aidetector.api.Filter
import com.eschouten.aidetector.api.Recording
import com.eschouten.aidetector.api.Stage
import com.eschouten.aidetector.app.Listed
import com.eschouten.aidetector.texts.capital
import com.eschouten.aidetector.texts.clock
import com.eschouten.aidetector.texts.counted
import com.eschouten.aidetector.texts.day
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.texts.today
import com.eschouten.aidetector.ui.Buttons
import com.eschouten.aidetector.ui.CheckLine
import com.eschouten.aidetector.ui.Empty
import com.eschouten.aidetector.ui.Failed
import com.eschouten.aidetector.ui.Glyph
import com.eschouten.aidetector.ui.Group
import com.eschouten.aidetector.ui.IconAction
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.LocalPlatform
import com.eschouten.aidetector.ui.LocalScope
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.MainButton
import com.eschouten.aidetector.ui.NameTag
import com.eschouten.aidetector.ui.Note
import com.eschouten.aidetector.ui.Over
import com.eschouten.aidetector.ui.PageFrame
import com.eschouten.aidetector.ui.Pick
import com.eschouten.aidetector.ui.Picture
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.QuietButton
import com.eschouten.aidetector.ui.SideButton
import com.eschouten.aidetector.ui.Space
import com.eschouten.aidetector.ui.Tone
import com.eschouten.aidetector.ui.Waiting
import com.eschouten.aidetector.ui.even
import com.eschouten.aidetector.ui.loaded
import com.eschouten.aidetector.ui.margin
import com.eschouten.aidetector.ui.pagePadding
import com.eschouten.aidetector.ui.rememberWork
import com.eschouten.aidetector.ui.shade
import kotlin.time.Instant
import kotlinx.datetime.LocalDate
import kotlinx.datetime.TimeZone
import kotlinx.datetime.atStartOfDayIn
import kotlinx.datetime.toLocalDateTime

@Composable
fun listed(filter: Filter): Listed {
  val session = LocalSession.current
  val scope = LocalScope.current
  val listed = remember(session, filter) { session.keep("recordings/${filter.asked()}") { Listed(session.api, scope, filter) } }
  LaunchedEffect(listed, session.revisions?.recordings) { listed.reload() }
  return listed
}

@Composable
fun RecordingsPage(filter: Filter) {
  val pages = LocalPages.current
  val listed = listed(filter)
  var saving by remember { mutableStateOf(false) }
  val names = categoryNames()
  PageFrame(
    t("Recordings"),
    detail = listed.items?.let { counted(listed.total, "{count} recording", "{count} recordings") },
    actions = {
      IconAction(Icons.Time, t("The last days"), { pages.go(Route.Days) })
      IconAction(Icons.Save, t("Save recordings"), { saving = true }, enabled = listed.total > 0)
    },
  ) {
    Column(Modifier.fillMaxSize()) {
      Filters(filter, names) { pages.replace(Route.Recordings(it)) }
      Recorded(listed, names)
    }
  }
  if (saving) SaveSheet(filter, names) { saving = false }
}

@Composable
private fun Recorded(listed: Listed, names: Map<String, String>) {
  val pages = LocalPages.current
  val items = listed.items
  val problem = listed.problem
  if (items == null) {
    if (problem != null) Failed(problem, listed::reload, Modifier.padding(margin)) else Waiting()
    return
  }
  if (items.isEmpty()) {
    if (listed.filter == Filter()) Empty(Icons.Recordings, t("Nothing recorded yet"), t("What a detector sees shows here, and is kept until you remove it."))
    else Empty(Icons.Search, t("No results"), t("No recording matches your choice.")) {
      SideButton(t("Show them all"), { pages.replace(Route.Recordings()) })
    }
    return
  }
  val grid = rememberLazyGridState()
  LaunchedEffect(listed) {
    snapshotFlow { (grid.layoutInfo.visibleItemsInfo.lastOrNull()?.index ?: 0) to grid.layoutInfo.totalItemsCount }
      .collect { (last, count) -> if (last > count - 8) listed.more() }
  }
  LazyVerticalGrid(
    GridCells.Adaptive(300.dp),
    Modifier.fillMaxSize(),
    grid,
    pagePadding(),
    horizontalArrangement = Arrangement.spacedBy(Space.l),
    verticalArrangement = Arrangement.spacedBy(Space.l),
  ) {
    if (listed.unreadable > 0) item("unreadable", { GridItemSpan(maxLineSpan) }) {
      Note(counted(listed.unreadable, "{count} recording is damaged and cannot be shown.", "{count} recordings are damaged and cannot be shown."), Tone.Warning)
    }
    if (problem != null) item("problem", { GridItemSpan(maxLineSpan) }) { Failed(problem, listed::reload) }
    items.groupBy { it.start.date }.forEach { (date, recordings) ->
      item("day/$date", { GridItemSpan(maxLineSpan) }) {
        Text(capital(day(date)), Modifier.padding(top = Space.m, bottom = Space.xs).semantics { heading() }, style = MaterialTheme.typography.titleSmall)
      }
      items(recordings, { it.id }) { recording ->
        RecordingCard(recording, names, { pages.go(Route.Site(View.Moment(recording.id))) }, listed::take)
      }
    }
  }
}

// ---- one of them ------------------------------------------------------------------------

/** Its picture, with how long it is. */
@Composable
private fun Still(recording: Recording, modifier: Modifier = Modifier) {
  val session = LocalSession.current
  val dismissed = recording.stage == Stage.Wrong
  Picture(recording.picture?.let { session.api.media(recording, it) }, null, modifier.alpha(if (dismissed) 0.6f else 1f)) {
    Box(Modifier.fillMaxSize().padding(Space.s), Alignment.BottomEnd) {
      Text(
        length(recording),
        Modifier.background(Color.Black.copy(alpha = 0.65f), RoundedCornerShape(6.dp)).padding(horizontal = 6.dp, vertical = 2.dp),
        color = Color.White,
        style = MaterialTheme.typography.labelSmall.even,
      )
    }
  }
}

/** The picture in which the detector was surest, with what it found drawn on it. */
val Recording.picture: String? get() = "best.jpg".takeIf { it in media } ?: media.firstOrNull { it.endsWith(".jpg") }
val Recording.clip: String? get() = media.firstOrNull { it.endsWith(".mp4") }

/** Large enough to see what happens, and to say so at once. */
@Composable
private fun RecordingCard(recording: Recording, names: Map<String, String>, onClick: () -> Unit, onReviewed: (Recording) -> Unit) {
  val snapshot = LocalSession.current.snapshot
  Column(Modifier.clip(MaterialTheme.shapes.large).clickable(onClick = onClick)) {
    Still(recording, Modifier.fillMaxWidth().aspectRatio(16f / 9).clip(MaterialTheme.shapes.large))
    Row(Modifier.padding(start = Space.xs), verticalAlignment = Alignment.CenterVertically) {
      Column(Modifier.weight(1f).padding(vertical = Space.s), Arrangement.spacedBy(Space.xs)) {
        FlowRow(horizontalArrangement = Arrangement.spacedBy(Space.s), verticalArrangement = Arrangement.spacedBy(Space.xs), itemVerticalAlignment = Alignment.CenterVertically) {
          val who = recording.individuals.orEmpty().filter { it.names.isNotEmpty() }
          who.forEach { NameTag(it.names.joinToString(" / "), MaterialTheme.typography.titleMedium.fontSize, sure = it.name != null) }
          Text(snapshot.called(recording, names), style = MaterialTheme.typography.labelLarge)
        }
        Text(
          listOfNotNull(clock(recording.start.time), snapshot.cameraName(recording.camera)).joinToString(" · "),
          color = MaterialTheme.colorScheme.onSurfaceVariant, maxLines = 1, overflow = TextOverflow.Ellipsis, style = MaterialTheme.typography.bodySmall.even,
        )
      }
      ReviewButtons(recording, onReviewed)
    }
  }
}

/** Says whether the detector was right. The same button again takes it back. */
@Composable
private fun ReviewButtons(recording: Recording, onReviewed: (Recording) -> Unit) {
  val api = LocalSession.current.api
  val work = rememberWork()
  val own = recording.review?.validated
  fun say(right: Boolean) = work.start { onReviewed(api.review(recording.id, right.takeIf { own != right })) }
  Row {
    listOf(Stage.Right to true, Stage.Wrong to false).forEach { (stage, right) ->
      val its = recording.stage == stage
      val icon = if (right) (if (its) Icons.RightFilled else Icons.Right) else if (its) Icons.WrongFilled else Icons.Wrong
      IconButton({ say(right) }, enabled = !work.busy) {
        Icon(icon, words(stage), tint = if (its) stage.tone.shade.ink else MaterialTheme.colorScheme.onSurfaceVariant)
      }
    }
  }
}

// ---- which of them ----------------------------------------------------------------------

@Composable
private fun Filters(filter: Filter, names: Map<String, String>, onChange: (Filter) -> Unit) {
  val snapshot = LocalSession.current.snapshot
  var days by remember { mutableStateOf(false) }
  Row(
    Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(horizontal = margin),
    Arrangement.spacedBy(Space.s),
    Alignment.CenterVertically,
  ) {
    filter.individual?.let { name ->
      InputChip(
        true, { onChange(filter.copy(kind = null, individual = null)) }, { Text(snapshot.kind(filter.kind).called(name)) },
        trailingIcon = { Icon(Icons.Close, t("Show everyone"), Modifier.size(18.dp)) },
      )
    }
    val everything = listOf<Pair<String?, String>>(null to t("Everything"))
    if (names.size > 1) Pick(t("Type"), everything + names.toList(), filter.category, { onChange(filter.copy(category = it)) })
    Pick(t("Result"), listOf<Pair<Stage?, String>>(null to t("All results")) + Stage.entries.map { it to words(it) }, filter.stage, { onChange(filter.copy(stage = it)) })
    if (snapshot.cameras.size > 1) {
      Pick(t("Camera"), listOf<Pair<String?, String>>(null to t("All cameras")) + snapshot.cameras.map { it.id to it.name }, filter.camera, { onChange(filter.copy(camera = it)) })
    }
    InputChip(
      filter.since != null,
      { if (filter.since == null) days = true else onChange(filter.copy(since = null, until = null)) },
      { Text(span(filter) ?: t("Days")) },
      trailingIcon = { Icon(if (filter.since == null) Icons.Day else Icons.Close, null, Modifier.size(18.dp)) },
    )
  }
  if (days) DaysDialog({ days = false }) { since, until -> onChange(filter.copy(since = since, until = until)) }
}

/** The days that were chosen. */
private fun span(filter: Filter): String? {
  val since = filter.since ?: return null
  val until = filter.until ?: return t("Since {day}", "day" to day(since))
  return capital(if (since == until) day(since) else "${day(since)} – ${day(until)}")
}

@Composable
private fun DaysDialog(onClose: () -> Unit, onDays: (LocalDate, LocalDate) -> Unit) {
  val state = rememberDateRangePickerState(
    initialDisplayedMonthMillis = today().atStartOfDayIn(TimeZone.UTC).toEpochMilliseconds(),
    yearRange = 2020..today().year,
  )
  fun date(millis: Long) = Instant.fromEpochMilliseconds(millis).toLocalDateTime(TimeZone.UTC).date
  DatePickerDialog(
    onClose,
    confirmButton = {
      QuietButton(t("Show"), {
        state.selectedStartDateMillis?.let { since -> onDays(date(since), date(state.selectedEndDateMillis ?: since)) }
        onClose()
      }, enabled = state.selectedStartDateMillis != null)
    },
    dismissButton = { QuietButton(t("Cancel"), onClose) },
  ) {
    DateRangePicker(state, Modifier.weight(1f), title = {}, headline = { Text(t("Which days"), Modifier.padding(Space.xl), style = MaterialTheme.typography.titleLarge) }, showModeToggle = false)
  }
}

// ---- to take along ----------------------------------------------------------------------

/** What a file holds of these recordings, or of who has a name. */
@Composable
private fun SaveSheet(filter: Filter, names: Map<String, String>, onClose: () -> Unit) {
  val session = LocalSession.current
  val platform = LocalPlatform.current
  val listed = listed(filter)
  val pictures = loaded("named-pictures") { session.api.countNamedPictures() }.value ?: 0
  var photos by remember { mutableStateOf(false) }
  val work = rememberWork()
  val chosen = listOfNotNull(filter.category?.let { names[it] ?: it }, filter.stage?.let(::words), session.snapshot.cameraName(filter.camera), filter.individual, span(filter))
  Over(t("Save recordings"), onClose, detail = chosen.joinToString(" · ").ifEmpty { t("All recordings. Make a choice above the list to save fewer.") }) {
    Group {
      CheckLine(t("Only the photos"), photos, { photos = it }, t("Without clips and without boxes: a small file, to improve a model with."))
    }
    Buttons {
      MainButton(
        counted(listed.total, "Save {count} recording", "Save {count} recordings"),
        {
          work.start {
            platform.save(session.api, session.api.export(filter, photos), "recordings.zip")
            onClose()
          }
        },
        icon = Icons.Save,
        busy = work.busy,
        enabled = listed.total > 0,
      )
    }
    ProblemNote(work.problem)
    if (pictures > 0) Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(Space.m)) {
      Glyph(Icons.Names)
      Quiet(t("The pictures under each name can be saved as well, to train a model with."), Modifier.weight(1f))
      QuietButton(counted(pictures, "Save {count} picture", "Save {count} pictures"), {
        work.start { platform.save(session.api, session.api.namedPictures, "names.zip") }
      }, enabled = !work.busy)
    }
  }
}
