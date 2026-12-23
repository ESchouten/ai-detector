// When the cameras were really watched, and what was recorded then.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.LocalPages
import com.eschouten.aidetector.Route
import com.eschouten.aidetector.api.CameraHistory
import com.eschouten.aidetector.api.History
import com.eschouten.aidetector.api.Stage
import com.eschouten.aidetector.api.Stretch
import com.eschouten.aidetector.texts.clock
import com.eschouten.aidetector.texts.duration
import com.eschouten.aidetector.texts.here
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.texts.weekday
import com.eschouten.aidetector.ui.Card
import com.eschouten.aidetector.ui.Loaded
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.OneOf
import com.eschouten.aidetector.ui.Page
import com.eschouten.aidetector.ui.PageWidth
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.Show
import com.eschouten.aidetector.ui.Space
import com.eschouten.aidetector.ui.Tone
import com.eschouten.aidetector.ui.even
import com.eschouten.aidetector.ui.loaded
import com.eschouten.aidetector.ui.shade
import kotlinx.coroutines.delay
import kotlinx.datetime.LocalDateTime
import kotlinx.datetime.LocalTime
import kotlinx.datetime.TimeZone
import kotlinx.datetime.toInstant
import kotlin.math.abs
import kotlin.time.Duration
import kotlin.time.Duration.Companion.hours
import kotlin.time.Duration.Companion.minutes
import kotlin.time.Duration.Companion.seconds
import kotlin.time.Instant

private const val HOUR = 1
private const val DAY = 24
private const val WEEK = 168

private fun periods() = listOf(HOUR to t("1 hour"), DAY to t("24 hours"), WEEK to t("7 days"))

/** What the last hours looked like, read again every minute. */
@Composable
private fun history(hours: Int): Loaded<History> {
  val session = LocalSession.current
  val history = loaded("history/$hours", session.revisions?.recordings) { session.api.history(hours) }
  LaunchedEffect(history) {
    while (true) {
      delay(60.seconds)
      history.reload()
    }
  }
  return history
}

@Composable
fun DaysPage() {
  val cameras = LocalSession.current.snapshot.cameras
  var hours by rememberSaveable { mutableStateOf(DAY) }
  Page(t("The last days"), PageWidth.media, t("When the cameras were watched, and what was recorded")) {
    OneOf(periods(), hours, { hours = it })
    history(hours).Show { history ->
      Column(verticalArrangement = Arrangement.spacedBy(Space.l)) {
        cameras.forEach { camera -> Card { Column(Modifier.padding(Space.l)) { Line(camera.name, history, camera.id, hours) } } }
        Legend()
      }
    }
  }
}

/** Of one camera, on its own page. */
@Composable
fun LastDays(camera: String) {
  var hours by rememberSaveable { mutableStateOf(DAY) }
  Card {
    Column(Modifier.padding(Space.l), Arrangement.spacedBy(Space.m)) {
      history(hours).Show { history -> Column { Line(t("The last days"), history, camera, hours) } }
      OneOf(periods(), hours, { hours = it }, Modifier.fillMaxWidth())
    }
  }
}

private fun watched(history: CameraHistory): Duration =
  history.watched.filter { it.state == Stretch.State.Watched }.fold(Duration.ZERO) { sum, it -> sum + (it.until - it.since) }

@Composable
private fun Line(title: String, history: History, camera: String, hours: Int) {
  val its = history.cameras[camera] ?: CameraHistory(emptyList(), emptyList())
  val pages = LocalPages.current
  val measurer = rememberTextMeasurer()
  val colors = Colors(
    Tone.Good.shade.ink.copy(alpha = 0.32f), Tone.Warning.shade.ink.copy(alpha = 0.45f), Tone.Bad.shade.ink.copy(alpha = 0.55f),
    MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.35f), MaterialTheme.colorScheme.surfaceContainerHigh,
    MaterialTheme.colorScheme.onSurface, MaterialTheme.typography.labelSmall.even.copy(MaterialTheme.colorScheme.onSurfaceVariant),
  )
  val seen = watched(its)
  val told = if (seen == Duration.ZERO) t("Not watched") else t("Watched {time}", "time" to duration(seen))
  Row(Modifier.padding(bottom = Space.s), verticalAlignment = Alignment.CenterVertically) {
    Text(title, Modifier.weight(1f), style = MaterialTheme.typography.labelLarge)
    Text(told, color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall)
  }
  val span = history.until - history.since
  fun place(at: Instant) = ((at - history.since) / span).toFloat().coerceIn(0f, 1f)
  Canvas(
    Modifier.fillMaxWidth().height(62.dp).semantics { contentDescription = "$title: $told" }.pointerInput(its) {
      detectTapGestures { at ->
        its.recordings.minByOrNull { abs(place(it.at) * size.width - at.x) }
          ?.takeIf { abs(place(it.at) * size.width - at.x) < 16.dp.toPx() }
          ?.let { pages.go(Route.OneRecording(it.recording)) }
      }
    },
  ) {
    val high = 40.dp.toPx()
    drawRoundRect(colors.empty, size = Size(size.width, high), cornerRadius = CornerRadius(8.dp.toPx()))
    its.watched.forEach { stretch ->
      val left = place(stretch.since) * size.width
      drawStretch(stretch.state, left, place(stretch.until) * size.width - left, high, colors)
    }
    drawTimes(history, hours, high, measurer, colors.text, ::place)
    its.recordings.forEach { moment ->
      val wide = 4.dp.toPx()
      val left = (place(moment.at) * size.width - wide / 2).coerceIn(0f, size.width - wide)
      val color = colors.recording.copy(alpha = if (moment.stage == Stage.Wrong) 0.35f else 1f)
      drawRoundRect(color, Offset(left, 5.dp.toPx()), Size(wide, high - 10.dp.toPx()), CornerRadius(wide / 2))
    }
  }
}

private class Colors(
  val watched: Color, val connecting: Color, val offline: Color, val off: Color, val empty: Color, val recording: Color, val text: TextStyle,
)

private fun DrawScope.drawStretch(state: Stretch.State, left: Float, wide: Float, high: Float, colors: Colors) = when (state) {
  Stretch.State.Watched -> drawRect(colors.watched, Offset(left, 0f), Size(wide, high))
  Stretch.State.Connecting -> drawRect(colors.connecting, Offset(left, 0f), Size(wide, high))
  Stretch.State.Offline -> drawRect(colors.offline, Offset(left, 0f), Size(wide, high))
  Stretch.State.Paused -> drawStriped(colors.off, left, wide, high)
  Stretch.State.Stopped -> drawStriped(colors.offline, left, wide, high)
}

private fun DrawScope.drawStriped(color: Color, left: Float, wide: Float, high: Float) = clipRect(left, 0f, left + wide, high) {
  val step = 7.dp.toPx()
  var x = left - high
  while (x < left + wide) {
    drawLine(color, Offset(x, high), Offset(x + high, 0f), 2.dp.toPx())
    x += step
  }
}

/** Every ten minutes of an hour, three hours of a day, and midnight in a week. */
private fun DrawScope.drawTimes(history: History, hours: Int, high: Float, measurer: TextMeasurer, style: TextStyle, place: (Instant) -> Float) {
  val zone = TimeZone.currentSystemDefault()
  val step = when (hours) {
    HOUR -> 10.minutes
    DAY -> 3.hours
    else -> 24.hours
  }
  var at = LocalDateTime(history.since.here().date, LocalTime(0, 0)).toInstant(zone)
  while (at < history.until) {
    if (at > history.since) {
      val x = place(at) * size.width
      drawLine(style.color.copy(alpha = 0.25f), Offset(x, 0f), Offset(x, high), 1.dp.toPx())
      val text = measurer.measure(if (hours == WEEK) weekday(at.here().date) else clock(at.here().time), style)
      val left = x - text.size.width / 2f
      if (left > 0 && left + text.size.width < size.width) drawText(text, topLeft = Offset(left, high + 4.dp.toPx()))
    }
    at += step
  }
}

/** What the colours mean. */
@Composable
private fun Legend() = FlowRow(horizontalArrangement = Arrangement.spacedBy(Space.l), verticalArrangement = Arrangement.spacedBy(Space.xs)) {
  val quiet = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.35f)
  val (good, warning, bad) = listOf(Tone.Good.shade.ink.copy(alpha = 0.32f), Tone.Warning.shade.ink.copy(alpha = 0.45f), Tone.Bad.shade.ink.copy(alpha = 0.55f))
  listOf(
    Triple(t("Watched"), good, false), Triple(t("Connecting"), warning, false), Triple(t("Camera offline"), bad, false),
    Triple(t("Paused by a user"), quiet, true), Triple(t("AI Detector was not running"), bad, true),
  ).forEach { (text, color, striped) ->
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
      Canvas(Modifier.size(14.dp).clip(MaterialTheme.shapes.extraSmall)) {
        if (striped) drawStriped(color, 0f, size.width, size.height) else drawRect(color)
      }
      Quiet(text)
    }
  }
}
