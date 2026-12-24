// What asks for a person, one at a time: who it is about, what is going on, and what there is to do.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.relocation.BringIntoViewRequester
import androidx.compose.foundation.relocation.bringIntoViewRequester
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.layout.layout
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.LocalPages
import com.eschouten.aidetector.Route
import com.eschouten.aidetector.api.Attention
import com.eschouten.aidetector.api.Best
import com.eschouten.aidetector.api.By
import com.eschouten.aidetector.api.Doing
import com.eschouten.aidetector.api.Matter
import com.eschouten.aidetector.texts.clock
import com.eschouten.aidetector.texts.here
import com.eschouten.aidetector.texts.moment
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.EarTag
import com.eschouten.aidetector.ui.Field
import com.eschouten.aidetector.ui.Loaded
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.MainButton
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.QuietButton
import com.eschouten.aidetector.ui.SideButton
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
import kotlinx.datetime.LocalDateTime
import kotlinx.datetime.TimeZone
import kotlinx.datetime.toInstant

/** What asks for a person now, and what did. Some of it goes by itself after a day. */
@Composable
fun attention(): Loaded<Attention> {
  val session = LocalSession.current
  return loaded("attention", session.revisions?.let { it.recordings to it.individuals }, every = 1.minutes) { session.api.attention() }
}

/** Whom it is about, each on their tag. When nobody can tell which of them, the tags are white. */
@Composable
fun Tagged(matter: Matter, size: TextUnit) {
  val pages = LocalPages.current
  val sure = matter.who.size == 1
  matter.who.forEach { who -> EarTag(who.name, size, sure = sure) { pages.go(Route.One(matter.kind.orEmpty(), who.name)) } }
  if (matter.who.isEmpty()) matter.unnamed.firstOrNull()?.resembles?.firstOrNull()?.let { EarTag(it, size, sure = false) }
}

/** What the connected system knows that matters here, and of whom when that is a question. */
@Composable
fun MatterFacts(matter: Matter, modifier: Modifier = Modifier) = Column(modifier) {
  matter.who.filter { it.facts.isNotEmpty() }.forEach { who ->
    val facts = who.facts.joinToString(", ")
    Text(
      if (matter.who.size == 1) facts else "${who.name}: $facts", color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodyMedium,
    )
  }
}

// ---- when ------------------------------------------------------------------------------

private fun LocalDateTime.instant() = toInstant(TimeZone.currentSystemDefault())

/** The time, as it goes on. */
@Composable
fun now(): Instant = produceState(Clock.System.now()) {
  while (true) {
    delay(60.seconds - (value.toEpochMilliseconds() % 60_000).milliseconds)
    value = Clock.System.now()
  }
}.value

/** When it is best done, with how far along that is now. */
@Composable
fun BestTime(best: Best) {
  val (since, until, now) = Triple(best.since.instant(), best.until.instant(), now())
  // What came before and comes after shows a little too, as far as now is in it.
  val room = (until - since) / 5
  val from = minOf(since - room, now - 1.hours)
  val span = maxOf(until + room, now + 1.hours) - from
  fun place(at: Instant) = ((at - from) / span).toFloat()
  val about = t("Best time: from {since} until {until}", "since" to moment(best.since), "until" to moment(best.until))
  Column(Modifier.clearAndSetSemantics { contentDescription = about }, Arrangement.spacedBy(Space.s)) {
    Text(t("Best time"), Modifier.padding(bottom = Space.xs), style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.Bold))
    Box(Modifier.fillMaxWidth().height(22.dp), Alignment.CenterStart) {
      Box(Modifier.fillMaxWidth().height(12.dp).background(MaterialTheme.colorScheme.surfaceContainerHighest, CircleShape))
      Box(Modifier.part(place(since), place(until)).height(12.dp).background(MaterialTheme.colorScheme.primaryContainer, CircleShape))
      Box(Modifier.at(place(now)).width(4.dp).fillMaxHeight().background(MaterialTheme.colorScheme.onSurface, CircleShape))
    }
    Box(Modifier.fillMaxWidth()) {
      val quiet = MaterialTheme.typography.bodySmall.even.copy(MaterialTheme.colorScheme.onSurfaceVariant)
      Text(clock(best.since.time), Modifier.at(place(since), 0f), style = quiet)
      Text(clock(best.until.time), Modifier.at(place(until), 1f), style = quiet)
      Text(t("now"), Modifier.at(place(now)), style = MaterialTheme.typography.bodySmall.copy(fontWeight = FontWeight.Bold))
    }
  }
}

/** From one place of the width to another. */
private fun Modifier.part(from: Float, to: Float) = layout { measurable, constraints ->
  val wide = ((to - from) * constraints.maxWidth).toInt()
  val placeable = measurable.measure(constraints.copy(minWidth = wide, maxWidth = wide))
  layout(constraints.maxWidth, placeable.height) { placeable.place((from * constraints.maxWidth).toInt(), 0) }
}

/** At a place of the width, with so much of itself before that, and never outside. */
private fun Modifier.at(place: Float, before: Float = 0.5f) = layout { measurable, constraints ->
  val placeable = measurable.measure(constraints.copy(minWidth = 0))
  layout(constraints.maxWidth, placeable.height) {
    placeable.place((place * constraints.maxWidth - before * placeable.width).toInt().coerceIn(0, maxOf(0, constraints.maxWidth - placeable.width)), 0)
  }
}

// ---- what a person does -----------------------------------------------------------------

private val By?.isYou get() = this?.you == true

/** Who said something about it, as the first word of a sentence. */
private fun By?.named(): String = when {
  isYou -> t("You")
  else -> this?.name ?: t("Somebody")
}

/** What has been said about it already. */
@Composable
fun matterState(matter: Matter): String? = when (matter.state) {
  Matter.State.Going -> if (matter.by.isYou) t("You are going to look. Everybody sees that.") else t("{who} is going to look.", "who" to matter.by.named())
  Matter.State.Later -> matter.again?.let { t("It rings again at {time}.", "time" to clock(it.here().time)) }
  else -> null
}

/** What is asked before something can be noted as done. */
private enum class Question { Who, Note }

/** The buttons under it: to go and look, to say that it is done, or that nothing was going on. What
 *  that is about is asked first when nobody knows, and then what there is to know of it. */
@Composable
fun MatterButtons(matter: Matter, modifier: Modifier = Modifier, onSaid: (Attention) -> Unit) {
  val api = LocalSession.current.api
  val work = rememberWork()
  var question by remember(matter.recordings.last(), matter.state) { mutableStateOf<Question?>(null) }
  var who by remember(matter.recordings.last()) { mutableStateOf<String?>(null) }
  fun say(state: Doing.What, note: String? = null) = work.start {
    onSaid(api.say(Doing(matter.recordings, state, who, note)))
    question = null
  }
  fun did() = when {
    matter.act != null && matter.who.size > 1 && who == null -> question = Question.Who
    matter.ask != null -> question = Question.Note
    else -> say(Doing.What.Done)
  }
  Column(modifier.fillMaxWidth(), Arrangement.spacedBy(Space.m)) {
    ProblemNote(work.problem)
    when (question) {
      Question.Who -> Asking(t("Which one?")) {
        matter.who.forEach { one ->
          EarTag(one.name, MaterialTheme.typography.titleLarge.fontSize) {
            who = one.name
            did()
          }
        }
        QuietButton(t("Cancel"), { question = null })
      }
      Question.Note -> Asking(matter.ask.orEmpty()) {
        matter.notes.forEach { note -> SideButton(note, { say(Doing.What.Done, note) }, enabled = !work.busy) }
        var typed by remember { mutableStateOf("") }
        Field(t("Name or number"), typed, { typed = it.take(80) }, onDone = { if (typed.isNotBlank()) say(Doing.What.Done, typed.trim()) })
        if (typed.isBlank()) SideButton(t("Fill in later"), { say(Doing.What.Done) }, busy = work.busy)
        else MainButton(t("Save"), { say(Doing.What.Done, typed.trim()) }, busy = work.busy)
        QuietButton(t("Cancel"), { question = null })
      }
      null -> {
        matterState(matter)?.let { Text(it, style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.SemiBold)) }
        FlowRow(horizontalArrangement = Arrangement.spacedBy(10.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
          val wide = Modifier.weight(1f)
          if (matter.go && matter.state != Matter.State.Going) MainButton(t("I am going to look"), { say(Doing.What.Going) }, wide, busy = work.busy)
          else MainButton(matter.act ?: t("Seen"), ::did, wide, busy = work.busy)
          SideButton(t("Not right"), { say(Doing.What.Wrong) }, enabled = !work.busy)
        }
      }
    }
  }
}

@Composable
private fun Asking(question: String, answers: @Composable () -> Unit) {
  // It is higher than the buttons that it takes the place of.
  val view = remember { BringIntoViewRequester() }
  LaunchedEffect(question) { view.bringIntoView() }
  Column(Modifier.bringIntoViewRequester(view), Arrangement.spacedBy(Space.m)) {
    Text(question, style = MaterialTheme.typography.titleMedium)
    FlowRow(
      horizontalArrangement = Arrangement.spacedBy(10.dp), verticalArrangement = Arrangement.spacedBy(10.dp), itemVerticalAlignment = Alignment.CenterVertically,
    ) { answers() }
  }
}

/** What came of it, in a few words. */
@Composable
fun outcome(matter: Matter): String {
  val by = matter.by?.takeUnless { it.you }?.name
  val what = when (matter.state) {
    Matter.State.Done -> listOfNotNull(matter.act ?: matter.called, matter.note)
    Matter.State.Wrong -> listOf(matter.called, t("false alarm"))
    else -> listOf(matter.called)
  }
  return (what + listOfNotNull(by)).joinToString(", ")
}
