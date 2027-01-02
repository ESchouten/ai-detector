// What asks for a person now, and nothing else: whoever has done it all is ready.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.LocalPages
import com.eschouten.aidetector.Route
import com.eschouten.aidetector.View
import com.eschouten.aidetector.api.Attention
import com.eschouten.aidetector.api.Coming
import com.eschouten.aidetector.api.Doing
import com.eschouten.aidetector.api.Filter
import com.eschouten.aidetector.api.Matter
import com.eschouten.aidetector.api.Naming
import com.eschouten.aidetector.api.Snapshot
import com.eschouten.aidetector.api.Stage
import com.eschouten.aidetector.api.Unnamed
import com.eschouten.aidetector.texts.brief
import com.eschouten.aidetector.texts.capital
import com.eschouten.aidetector.texts.clock
import com.eschouten.aidetector.texts.counted
import com.eschouten.aidetector.texts.day
import com.eschouten.aidetector.texts.here
import com.eschouten.aidetector.texts.instant
import com.eschouten.aidetector.texts.moment
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.texts.today
import com.eschouten.aidetector.texts.wholeDay
import com.eschouten.aidetector.ui.Card
import com.eschouten.aidetector.ui.Failed
import com.eschouten.aidetector.ui.Fixed
import com.eschouten.aidetector.ui.Glyph
import com.eschouten.aidetector.ui.Group
import com.eschouten.aidetector.ui.IconAction
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.Inside
import com.eschouten.aidetector.ui.LivePicture
import com.eschouten.aidetector.ui.LocalPlatform
import com.eschouten.aidetector.ui.LocalRoom
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.NameTag
import com.eschouten.aidetector.ui.Picture
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.QuietButton
import com.eschouten.aidetector.ui.Section
import com.eschouten.aidetector.ui.Space
import com.eschouten.aidetector.ui.Tone
import com.eschouten.aidetector.ui.even
import com.eschouten.aidetector.ui.margin
import com.eschouten.aidetector.ui.rememberWork
import kotlin.time.Clock
import kotlin.time.Duration.Companion.hours
import kotlinx.datetime.DatePeriod
import kotlinx.datetime.minus

@Composable
fun TodayPart(onMonitoring: () -> Unit) {
  val session = LocalSession.current
  val room = LocalRoom.current
  val attention = LocalAttention.current
  val now = attention.value?.now.orEmpty()
  Column(
    Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = margin).padding(top = 20.dp, bottom = 40.dp),
    Arrangement.spacedBy(Space.xl),
  ) {
    Head(now, onMonitoring)
    AlarmingNote(onMore = onMonitoring)
    LocalPlatform.current.newerApp?.let { NewerAppNote(it) }
    val push = LocalPlatform.current.push
    if (push != null && !session.reachable && push.inbox.all.isNotEmpty()) Section(t("Alerts on this phone")) { ReceivedList(push) }
    attention.problem?.let { Failed(it, attention::reload) }
    val (alone, others) = now.partition { it.alone }
    alone.forEach { matter -> key(matter.recordings.last()) { Asks(listOf(matter)) { attention.value = it } } }
    // Those that can be about anyone are looked through together.
    others.groupBy { it.kind to it.called }.forEach { (what, matters) -> key(what) { Asks(matters) { attention.value = it } } }
    // Whoever has nothing to do sees how it is. Elsewhere the cameras stand beside this.
    if (attention.value != null && now.isEmpty() && room.phone) session.snapshot.cameras.firstOrNull()?.let { CameraTile(it) }
    Questions(now)
    attention.value?.let {
      ComingUp(it.coming)
      Earlier(it) { said -> attention.value = said }
    }
  }
}

/** How it goes, in one sentence. */
@Composable
private fun Head(matters: List<Matter>, onMonitoring: () -> Unit) = Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val health = session.health
  val at = now().here()
  Row(verticalAlignment = Alignment.CenterVertically) {
    Text(
      "${wholeDay(at.date)}, ${clock(at.time)}", Modifier.weight(1f), MaterialTheme.colorScheme.onSurfaceVariant,
      style = MaterialTheme.typography.labelLarge.copy(fontWeight = MaterialTheme.typography.labelMedium.fontWeight),
    )
    if (LocalRoom.current.phone) IconAction(Icons.Settings, t("Settings"), { pages.go(Route.Settings) })
  }
  Text(
    when {
      matters.isNotEmpty() -> session.snapshot.asking(matters)
      health.tone == Tone.Good -> t("All is quiet")
      else -> health.title
    },
    Modifier.semantics { heading() }, style = MaterialTheme.typography.headlineLarge,
  )
  val rest = when {
    health.tone == Tone.Good -> {
      val quiet = if (matters.isEmpty()) t("There is nothing for you to do.") else t("The rest is quiet.")
      "$quiet ${counted(session.status.watched, "{count} camera is watching.", "{count} cameras are watching.")}"
    }
    // A note below says what is wrong.
    health.alarming || health.next == Health.Next.Choose -> null
    matters.isNotEmpty() -> health.title
    else -> health.detail
  }
  if (rest != null) Text(
    rest, Modifier.clip(MaterialTheme.shapes.extraSmall).clickable(onClickLabel = t("More"), onClick = onMonitoring),
    MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodyMedium,
  )
}

/** 2 cows need attention. Of several without a name nobody knows how many cows they are. */
private fun Snapshot.asking(matters: List<Matter>): String {
  val known = matters.size == 1 || matters.all { it.who.isNotEmpty() }
  val kind = kind(matters.map { it.kind }.distinct().singleOrNull()).takeIf { known }
  val what = "what" to (kind?.run { if (matters.size == 1) one else many }.orEmpty())
  return if (kind == null) counted(matters.size, "{count} alert needs attention", "{count} alerts need attention")
  else counted(matters.size, "{count} {what} needs attention", "{count} {what} need attention", what)
}

// ---- one of them ------------------------------------------------------------------------

/** What asks for somebody: its picture, what it is and about whom, what is known of them, and what a
 *  person makes of it. Of several the chosen one shows large, with the others below it. */
@Composable
private fun Asks(matters: List<Matter>, onSaid: (Attention) -> Unit) = Card {
  val session = LocalSession.current
  val work = rememberWork()
  var chosen by remember { mutableStateOf<String?>(null) }
  val matter = matters.find { it.recordings.last() == chosen } ?: matters.first()
  Shown(matter, Modifier.fillMaxWidth().aspectRatio(16f / 9))
  Inside {
    Column(verticalArrangement = Arrangement.spacedBy(Space.xs)) {
      Row(horizontalArrangement = Arrangement.spacedBy(10.dp), verticalAlignment = Alignment.CenterVertically) {
        Title(matter, Modifier.weight(1f))
        times(matters.sumOf { it.recordings.size })?.let { Quiet(it) }
      }
      Row(horizontalArrangement = Arrangement.spacedBy(Space.s), verticalAlignment = Alignment.CenterVertically) {
        if (matter.live) Box(Modifier.size(9.dp).background(Fixed.live, CircleShape))
        Quiet(session.snapshot.whenAndWhere(matter))
      }
    }
    if (matters.size > 1) LazyRow(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
      items(matters, { it.recordings.last() }) { each ->
        Thing(brief(each.latest.start), session.snapshot.cameraName(each.latest.camera).orEmpty(), each == matter, { chosen = each.recordings.last() }) {
          Picture(each.latest.picture?.let { file -> session.api.media(each.latest, file) }, null, it)
        }
      }
    }
    MatterFacts(matter)
    matter.best?.let { BestTime(it) }
    MatterButtons(matter, onSaid)
    if (matters.size > 1) QuietButton(
      t("All seen"), { work.start { onSaid(session.api.say(Doing(matters.flatMap { it.recordings }, Doing.What.Seen))) } }, Modifier.fillMaxWidth(), busy = work.busy,
    )
    ProblemNote(work.problem)
  }
}

@Composable
private fun Title(matter: Matter, modifier: Modifier = Modifier) = FlowRow(
  modifier, Arrangement.spacedBy(10.dp), Arrangement.spacedBy(6.dp), itemVerticalAlignment = Alignment.CenterVertically,
) {
  val style = MaterialTheme.typography.headlineMedium
  Tagged(matter, style.fontSize)
  Text(matter.called, Modifier.semantics { heading() }, style = style)
}

/** 3 times, when it is more than once. */
private fun times(count: Int): String? = counted(count, "{count} time", "{count} times").takeIf { count > 1 }

/** Since when it is so, or when it was, and on which camera. */
private fun Snapshot.whenAndWhere(matter: Matter): String {
  val time = if (matter.since.date == today()) clock(matter.since.time) else moment(matter.since)
  val since = if (matter.live || matter.recordings.size > 1) t("Since {time}", "time" to time) else capital(time)
  return listOfNotNull(since, cameraName(matter.latest.camera)).joinToString(" · ")
}

/** It goes on while somebody reads this, so its camera shows that. */
private val Matter.live get() = go && latest.camera != null

/** Its camera as it is now, or the last that was recorded of it. */
@Composable
private fun Shown(matter: Matter, modifier: Modifier) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val camera = session.snapshot.camera(matter.latest.camera).takeIf { matter.live }
  val to = camera?.let { View.Camera(it.id) } ?: View.Moment(matter.latest.id)
  val tapped = modifier.clickable(onClickLabel = t("Look")) { pages.go(Route.Site(to)) }
  if (camera != null) LivePicture(camera, tapped) else Picture(matter.latest.picture?.let { session.api.media(matter.latest, it) }, null, tapped)
}

/** Where a sign is on a picture. */
@Composable
fun OnPicture(at: Alignment = Alignment.TopStart, sign: @Composable () -> Unit) = Box(Modifier.fillMaxSize().padding(Space.m), at) { sign() }

// ---- who that was -----------------------------------------------------------------------

private const val QUESTIONS = 2

/** Who can be the one in a picture. */
private class Asking(val kind: String, val sighting: String, val names: List<String>, val given: String? = null)

/** Asks who it was in what goes on now, or when a name does not fit how somebody looks. What a person
 *  does not know, this device asks no more. */
@Composable
private fun Questions(now: List<Matter>) {
  val session = LocalSession.current
  val platform = LocalPlatform.current
  var unknown by remember { mutableStateOf(platform.kept("unknown").orEmpty().split(' ').toSet()) }
  val doubts = session.snapshot.shownKinds.flatMap { kind ->
    overview(kind.id).value?.doubts.orEmpty().map { Asking(kind.id, it.sighting.id, listOf(it.given, it.suggested), it.given) }
  }
  val asked = now.flatMap { it.unnamed }.map { it.asking() } + doubts
  asked.distinctBy { it.sighting }.filter { it.sighting !in unknown }.take(QUESTIONS).forEach { question ->
    key(question.sighting) {
      Asked(question) {
        // The oldest ones are gone from what is asked by then.
        unknown = (unknown + question.sighting).toList().takeLast(50).toSet()
        platform.keep("unknown", unknown.joinToString(" "))
      }
    }
  }
}

private fun Unnamed.asking() = Asking(kind, sighting, resembles.take(3))

@Composable
private fun Asked(question: Asking, onUnknown: () -> Unit) {
  val session = LocalSession.current
  val work = rememberWork()
  var other by remember { mutableStateOf(false) }
  Row(horizontalArrangement = Arrangement.spacedBy(Space.l)) {
    Picture(session.api.picture(question.kind, question.sighting), null, Modifier.size(116.dp, 130.dp).clip(MaterialTheme.shapes.medium))
    Column(Modifier.weight(1f), Arrangement.spacedBy(10.dp)) {
      Text(if (question.given == null) t("Who is this?") else t("Who is this really?"), Modifier.semantics { heading() }, style = MaterialTheme.typography.titleMedium)
      FlowRow(horizontalArrangement = Arrangement.spacedBy(Space.s), verticalArrangement = Arrangement.spacedBy(Space.s), itemVerticalAlignment = Alignment.CenterVertically) {
        question.names.forEach { name ->
          NameTag(name, MaterialTheme.typography.titleLarge.fontSize, sure = false) {
            work.start { session.api.name(question.kind, Naming(listOf(question.sighting), name, confirmed = question.given == null)) }
          }
        }
        QuietButton(if (question.names.isEmpty()) t("Give a name") else t("Somebody else"), { other = true }, enabled = !work.busy)
        QuietButton(t("I do not know"), onUnknown, enabled = !work.busy)
      }
      ProblemNote(work.problem)
    }
  }
  if (other) NamingSheet(question.kind, Shown(question.sighting, question.given)) { other = false }
}

// ---- what is to come --------------------------------------------------------------------

/** The first for whom it is, and everyone for who asks. */
@Composable
private fun ComingUp(coming: List<Coming>) {
  if (coming.isEmpty()) return
  var open by remember { mutableStateOf<String?>(null) }
  Group(t("Coming up")) {
    coming.forEach { each ->
      BoxWithConstraints(Modifier.background(MaterialTheme.colorScheme.background)) {
        val (all, first) = (open == each.called) to across(maxWidth)
        val more = each.who.size > first
        Column(Modifier.padding(bottom = Space.m)) {
          Row(
            Modifier.clickable(more) { open = if (all) null else each.called }.heightIn(min = 48.dp),
            Arrangement.spacedBy(Space.s),
            Alignment.CenterVertically,
          ) {
            Text(each.called, Modifier.weight(1f), style = MaterialTheme.typography.labelLarge)
            Quiet("${each.who.size}")
            if (more) Glyph(Icons.Expand, modifier = Modifier.rotate(if (all) 180f else 0f))
          }
          Everyone(each.kind, if (all) each.who else each.who.take(first))
        }
      }
    }
  }
}

// ---- what is done -----------------------------------------------------------------------

@Composable
private fun Earlier(attention: Attention, onSaid: (Attention) -> Unit) {
  val pages = LocalPages.current
  if (attention.earlier.isEmpty() && attention.heldBack == 0) return
  Column {
    if (attention.earlier.isNotEmpty()) Text(t("Earlier"), Modifier.padding(bottom = Space.s).semantics { heading() }, style = MaterialTheme.typography.titleMedium)
    attention.earlier.forEach { matter -> key(matter.recordings.last()) { Past(matter, onSaid) } }
    if (attention.heldBack > 0) {
      HorizontalDivider()
      Text(
        counted(attention.heldBack, "{count} false alarm in the last day. Nobody was called for it.", "{count} false alarms in the last day. Nobody was called for them."),
        Modifier.fillMaxWidth().clickable {
          pages.go(Route.Recordings(Filter(stage = Stage.Wrong, since = today().minus(DatePeriod(days = 1)), until = today())))
        }.padding(vertical = 14.dp),
        MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodyMedium,
      )
    }
  }
}

@Composable
private fun Past(matter: Matter, onSaid: (Attention) -> Unit) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val work = rememberWork()
  val one = matter.who.singleOrNull()
  HorizontalDivider()
  Row(
    Modifier.fillMaxWidth().clickable {
      pages.go(if (one != null) Route.One(matter.kind.orEmpty(), one.name) else Route.Site(View.Moment(matter.latest.id)))
    }.heightIn(min = 60.dp).padding(vertical = Space.s),
    Arrangement.spacedBy(14.dp),
    Alignment.CenterVertically,
  ) {
    if (matter.who.isNotEmpty()) FlowRow(Modifier.widthIn(max = 160.dp), Arrangement.spacedBy(Space.xs), Arrangement.spacedBy(Space.xs)) {
      matter.who.forEach { NameTag(it.name, MaterialTheme.typography.titleLarge.fontSize * 0.85f, sure = one != null) }
    }
    Column(Modifier.weight(1f)) {
      Text(
        listOfNotNull(outcome(matter), session.snapshot.cameraName(matter.latest.camera).takeIf { matter.who.isEmpty() }).joinToString(", "), maxLines = 2, overflow = TextOverflow.Ellipsis,
        style = MaterialTheme.typography.bodyMedium,
      )
      // What was confirmed is not over: this is what is left of it to do.
      matter.best?.takeIf { matter.goesOn && one != null && now() < it.until.instant() }?.let {
        Text(words(it), color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall)
      }
    }
    Text(brief(matter.last), color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodyMedium.even)
    // Whoever tapped the wrong button sees that at once.
    val undone = matter.by?.you == true && matter.at?.let { Clock.System.now() - it < 1.hours } == true
    if (undone) IconAction(Icons.Undo, t("Undo"), { work.start { onSaid(session.api.say(Doing(matter.recordings, null))) } }, enabled = !work.busy)
  }
  ProblemNote(work.problem)
}
