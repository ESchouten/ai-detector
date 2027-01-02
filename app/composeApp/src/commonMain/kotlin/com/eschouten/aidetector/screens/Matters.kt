// What asks for a person, one at a time: who it is about, what is going on, and what there is to do.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.produceState
import androidx.compose.runtime.setValue
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.Layout
import androidx.compose.ui.layout.layout
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.LocalPages
import com.eschouten.aidetector.Route
import com.eschouten.aidetector.api.Attention
import com.eschouten.aidetector.api.Best
import com.eschouten.aidetector.api.Doing
import com.eschouten.aidetector.api.Matter
import com.eschouten.aidetector.api.Who
import com.eschouten.aidetector.texts.ago
import com.eschouten.aidetector.texts.clock
import com.eschouten.aidetector.texts.here
import com.eschouten.aidetector.texts.instant
import com.eschouten.aidetector.texts.moment
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.Loaded
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.NameTag
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.Space
import com.eschouten.aidetector.ui.even
import com.eschouten.aidetector.ui.loaded
import com.eschouten.aidetector.ui.rememberWork
import kotlin.time.Clock
import kotlin.time.Duration.Companion.hours
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.Duration.Companion.minutes
import kotlin.time.Duration.Companion.seconds
import kotlin.time.Instant
import kotlinx.coroutines.delay

/** What asks for a person now, and what did, for every page that says something of it. */
val LocalAttention = staticCompositionLocalOf<Loaded<Attention>> { error("No attention") }

/** Reads that again when something changes. Some of it goes by itself after a day. */
@Composable
fun attention(): Loaded<Attention> {
  val session = LocalSession.current
  return loaded("attention", session.revisions?.let { it.recordings to it.individuals }, every = 1.minutes) { session.api.attention() }
}

/** Whom it is about, each on their tag. When nobody can tell which of them, or whether it is them, the
 *  tags are white. */
@Composable
fun Tagged(matter: Matter, size: TextUnit) {
  val pages = LocalPages.current
  val sure = matter.who.size == 1
  matter.who.forEach { who -> NameTag(who.name, size, sure = sure) { pages.go(Route.One(matter.kind.orEmpty(), who.name)) } }
  if (matter.who.isEmpty()) matter.guesses.forEach { NameTag(it, size, sure = false) }
}

/** What the connected system knows that matters here, and of whom when that is a question. */
@Composable
fun MatterFacts(matter: Matter) {
  matter.who.filter { it.facts.isNotEmpty() }.forEach { who ->
    FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp), itemVerticalAlignment = Alignment.CenterVertically) {
      val style = MaterialTheme.typography.labelMedium
      if (matter.who.size > 1) Text(who.name, style = style)
      who.facts.forEach {
        Text(it, Modifier.border(1.dp, MaterialTheme.colorScheme.outlineVariant, CircleShape).padding(horizontal = 11.dp, vertical = 5.dp), MaterialTheme.colorScheme.onSurfaceVariant, style = style)
      }
    }
  }
  if (matter.canBe.isNotEmpty()) Column(verticalArrangement = Arrangement.spacedBy(Space.s)) {
    Text(t("It can be one of these"), style = MaterialTheme.typography.labelMedium)
    Everyone(matter.kind.orEmpty(), matter.canBe, sure = false)
  }
}

/** So many of them stand beside each other. */
fun across(width: Dp) = (width / 104.dp).toInt().coerceAtLeast(1)

/** Each on their tag, with what there is to say of them under it, and where to find them. */
@Composable
fun Everyone(kind: String, who: List<Who>, sure: Boolean? = null) = BoxWithConstraints {
  val pages = LocalPages.current
  val snapshot = LocalSession.current.snapshot
  val across = across(maxWidth)
  Column(verticalArrangement = Arrangement.spacedBy(Space.m)) {
    who.chunked(across).forEach { row ->
      Row(horizontalArrangement = Arrangement.spacedBy(Space.s)) {
        row.forEach { one ->
          Column(Modifier.weight(1f).clickable { pages.go(Route.One(kind, one.name)) }, Arrangement.spacedBy(Space.xs)) {
            NameTag(one.name, MaterialTheme.typography.titleLarge.fontSize * 0.85f, sure = sure)
            one.facts.forEach { Text(it, color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall) }
            one.last?.let { Text(listOfNotNull(snapshot.cameraName(it.camera), ago(it.at)).joinToString(", "), style = MaterialTheme.typography.bodySmall) }
          }
        }
        repeat(across - row.size) { Box(Modifier.weight(1f)) }
      }
    }
  }
}

// ---- when ------------------------------------------------------------------------------

/** The time, as it goes on. */
@Composable
fun now(): Instant = produceState(Clock.System.now()) {
  while (true) {
    delay(60.seconds - (value.toEpochMilliseconds() % 60_000).milliseconds)
    value = Clock.System.now()
  }
}.value

fun words(best: Best): String = t("Best time: from {since} until {until}", "since" to moment(best.since), "until" to moment(best.until))

/** When it is best done, with how far along that is now. */
@Composable
fun BestTime(best: Best) {
  val (since, until, now) = Triple(best.since.instant(), best.until.instant(), now())
  // What came before and comes after shows a little too, as far as now is in it.
  val room = (until - since) / 5
  val from = minOf(since - room, now - 1.hours)
  val span = maxOf(until + room, now + 1.hours) - from
  fun place(at: Instant) = ((at - from) / span).toFloat()
  val about = words(best)
  Column(Modifier.clearAndSetSemantics { contentDescription = about }, Arrangement.spacedBy(Space.s)) {
    Text(t("Best time"), Modifier.padding(bottom = Space.xs), style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.Bold))
    Box(Modifier.fillMaxWidth().height(22.dp), Alignment.CenterStart) {
      Box(Modifier.fillMaxWidth().height(12.dp).background(MaterialTheme.colorScheme.surfaceContainerHighest, CircleShape))
      Box(Modifier.part(place(since), place(until)).height(12.dp).background(MaterialTheme.colorScheme.primaryContainer, CircleShape))
      Box(Modifier.at(place(now)).width(4.dp).fillMaxHeight().background(MaterialTheme.colorScheme.onSurface, CircleShape))
    }
    // The first begins where it belongs, the second ends there, and now is around it.
    val words = listOf(Triple(since, 0f, clock(best.since.time)), Triple(until, 1f, clock(best.until.time)), Triple(now, 0.5f, t("now"))).sortedBy { it.first }
    Placed(words.map { (at, before) -> place(at) to before }) {
      words.forEach { (at, _, text) ->
        val style = MaterialTheme.typography.bodySmall.even
        Text(text, style = if (at == now) style.copy(fontWeight = FontWeight.Bold) else style.copy(MaterialTheme.colorScheme.onSurfaceVariant))
      }
    }
  }
}

/** Texts at their places of the width, each with so much of itself before that. In this order, and
 *  aside for each other where they would touch. */
@Composable
private fun Placed(places: List<Pair<Float, Float>>, texts: @Composable () -> Unit) = Layout(texts, Modifier.fillMaxWidth()) { measurables, constraints ->
  val each = measurables.map { it.measure(constraints.copy(minWidth = 0)) }
  val gap = 6.dp.roundToPx()
  val lefts = IntArray(each.size)
  var free = 0
  each.forEachIndexed { index, text ->
    val (place, before) = places[index]
    lefts[index] = maxOf(free, (place * constraints.maxWidth - before * text.width).toInt())
    free = lefts[index] + text.width + gap
  }
  free = constraints.maxWidth
  each.indices.reversed().forEach { index ->
    lefts[index] = minOf(lefts[index], free - each[index].width)
    free = lefts[index] - gap
  }
  layout(constraints.maxWidth, each.maxOf { it.height }) { each.forEachIndexed { index, text -> text.place(lefts[index], 0) } }
}

/** From one place of the width to another. */
private fun Modifier.part(from: Float, to: Float) = layout { measurable, constraints ->
  val wide = ((to - from) * constraints.maxWidth).toInt()
  val placeable = measurable.measure(constraints.copy(minWidth = wide, maxWidth = wide))
  layout(constraints.maxWidth, placeable.height) { placeable.place((from * constraints.maxWidth).toInt(), 0) }
}

/** Around a place of the width. */
private fun Modifier.at(place: Float) = layout { measurable, constraints ->
  val placeable = measurable.measure(constraints.copy(minWidth = 0))
  layout(constraints.maxWidth, placeable.height) { placeable.place((place * constraints.maxWidth).toInt() - placeable.width / 2, 0) }
}

// ---- what a person does -----------------------------------------------------------------

/** Asks whether the detector was right, with the same two answers wherever it does. The one that was
 *  [said] stands out. */
@Composable
fun Verdict(said: Boolean?, busy: Boolean, onSay: (Boolean) -> Unit) = Row(Modifier.fillMaxWidth().height(IntrinsicSize.Min), Arrangement.spacedBy(10.dp)) {
  listOf(true to t("Correct"), false to t("Not right")).forEach { (right, words) ->
    val chosen = said == right
    val icon = if (right) (if (chosen) Icons.RightFilled else Icons.Right) else if (chosen) Icons.WrongFilled else Icons.Wrong
    Answer(words, icon, chosen, !busy, Modifier.weight(1f).fillMaxHeight()) { onSay(right) }
  }
}

@Composable
private fun Answer(words: String, icon: ImageVector, chosen: Boolean, enabled: Boolean, modifier: Modifier, onClick: () -> Unit) {
  val colors = MaterialTheme.colorScheme
  Surface(
    chosen, onClick, modifier.heightIn(min = 54.dp), enabled, MaterialTheme.shapes.medium,
    if (chosen) colors.primary else colors.secondaryContainer, if (chosen) colors.onPrimary else colors.onSecondaryContainer,
  ) {
    Row(Modifier.padding(horizontal = Space.s), Arrangement.spacedBy(Space.s, Alignment.CenterHorizontally), Alignment.CenterVertically) {
      Icon(icon, null, Modifier.size(22.dp))
      Text(words, style = MaterialTheme.typography.labelLarge)
    }
  }
}

/** The buttons under it, to say whether it is right. */
@Composable
fun MatterButtons(matter: Matter, onSaid: (Attention) -> Unit) {
  val api = LocalSession.current.api
  val work = rememberWork()
  Column(Modifier.fillMaxWidth(), Arrangement.spacedBy(10.dp)) {
    ProblemNote(work.problem)
    matter.again?.let {
      Text(t("It rings again at {time}.", "time" to clock(it.here().time)), style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.SemiBold))
    }
    Verdict(null, work.busy) { right -> work.start { onSaid(api.say(Doing(matter.recordings, if (right) Doing.What.Right else Doing.What.Wrong))) } }
  }
}

/** What came of it, in a few words. */
@Composable
fun outcome(matter: Matter): String {
  val wrong = if (matter.state == Matter.State.Wrong) t("false alarm") else null
  return listOfNotNull(matter.called, wrong, matter.by?.takeUnless { it.you }?.name).joinToString(", ")
}
