// Somebody with a name: how it goes with them, where they are, and what there was.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.text.TextAutoSize
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.eschouten.aidetector.LocalPages
import com.eschouten.aidetector.Route
import com.eschouten.aidetector.View
import com.eschouten.aidetector.api.Fact
import com.eschouten.aidetector.api.Filter
import com.eschouten.aidetector.api.Individual
import com.eschouten.aidetector.api.Matter
import com.eschouten.aidetector.api.Naming
import com.eschouten.aidetector.api.Seen
import com.eschouten.aidetector.app.Live
import com.eschouten.aidetector.texts.ago
import com.eschouten.aidetector.texts.capital
import com.eschouten.aidetector.texts.clock
import com.eschouten.aidetector.texts.counted
import com.eschouten.aidetector.texts.day
import com.eschouten.aidetector.texts.here
import com.eschouten.aidetector.texts.moment
import com.eschouten.aidetector.texts.name
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.texts.today
import com.eschouten.aidetector.texts.value
import com.eschouten.aidetector.ui.Ask
import com.eschouten.aidetector.ui.Buttons
import com.eschouten.aidetector.ui.Empty
import com.eschouten.aidetector.ui.Fixed
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.LivePicture
import com.eschouten.aidetector.ui.Loaded
import com.eschouten.aidetector.ui.LocalBack
import com.eschouten.aidetector.ui.LocalRoom
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.MainButton
import com.eschouten.aidetector.ui.MoreMenu
import com.eschouten.aidetector.ui.Note
import com.eschouten.aidetector.ui.Over
import com.eschouten.aidetector.ui.PageWidth
import com.eschouten.aidetector.ui.Picture
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.QuietButton
import com.eschouten.aidetector.ui.Section
import com.eschouten.aidetector.ui.Show
import com.eschouten.aidetector.ui.Sign
import com.eschouten.aidetector.ui.SoftIcon
import com.eschouten.aidetector.ui.Space
import com.eschouten.aidetector.ui.Tone
import com.eschouten.aidetector.ui.WholeTag
import com.eschouten.aidetector.ui.even
import com.eschouten.aidetector.ui.loaded
import com.eschouten.aidetector.ui.margin
import com.eschouten.aidetector.ui.rememberWork
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.delay
import kotlinx.datetime.DatePeriod
import kotlinx.datetime.LocalDate
import kotlinx.datetime.daysUntil
import kotlinx.datetime.minus
import kotlinx.serialization.json.intOrNull

/** From so many days on, somebody is recognised well: in other light, and from other sides. */
private const val WELL_KNOWN = 3

@Composable
fun OnePart(id: String, name: String) {
  val session = LocalSession.current
  val kind = session.snapshot.kind(id)
  val overview = overview(id)
  Column(
    Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = margin).padding(top = if (LocalRoom.current.phone) 20.dp else 28.dp, bottom = 40.dp),
    Arrangement.spacedBy(26.dp),
    Alignment.CenterHorizontally,
  ) {
    overview.Show {
      val matters = loaded("attention/$id/$name", session.revisions?.recordings) { session.api.attention(id, name) }
      val matter = matters.value?.firstOrNull { matter -> matter.asks }
      // Who is in a recording can have left no other picture.
      val one = it.individuals.find { one -> one.name == name } ?: Individual(name, emptyList(), emptyList(), 0, provided = false, last = null)
      if (one.sightings.isEmpty() && one.last == null && matters.value?.isEmpty() == true) return@Show Empty(Icons.Names, t("This name no longer exists"), t("It was changed or removed."))
      val facts = if (session.snapshot.agrigate == null || kind?.agrigate != true) emptyList()
      else loaded("facts/$id/$name") { session.api.facts(id, name) }.value.orEmpty()
      Column(Modifier.widthIn(max = PageWidth.form).fillMaxWidth(), Arrangement.spacedBy(26.dp)) {
        val seen = seen(id, name)
        Top(id, one, matters.value.orEmpty().firstOrNull(), seen, overview)
        Following(id, one, seen)
        matter?.let { asks ->
          Column(verticalArrangement = Arrangement.spacedBy(14.dp)) {
            if (asks.state != Matter.State.Going) asks.best?.let { best -> BestTime(best) }
            val attention = attention()
            MatterButtons(asks) { said ->
              attention.value = said
              matters.reload()
            }
          }
        }
        Since(matters.value.orEmpty(), facts)
        Facts(facts)
        Recorded(id, name)
        if (one.shown.isNotEmpty()) Portraits(id, one)
      }
    }
  }
}

private val Matter.asks get() = state == Matter.State.Open || state == Matter.State.Going || state == Matter.State.Later

// ---- where they are ---------------------------------------------------------------------

/** On which camera somebody is now. It stays with the same one while that shows them, also when a
 *  detector misses them for a moment. */
@Composable
private fun seen(kind: String, name: String): Live.Sight? {
  val session = LocalSession.current
  session.snapshot.cameras.filter { camera -> session.snapshot.kindsOn(camera).any { it.id == kind } }
    .forEach { key(it.id) { session.live.Look(it.id, frames = true, pictures = false) } }
  val all = session.live.seen(kind, name)
  var last by remember(kind, name) { mutableStateOf<Live.Sight?>(null) }
  val now = all.find { it.camera == last?.camera } ?: all.firstOrNull()
  LaunchedEffect(now) {
    if (now == null) delay(5.seconds)
    last = now
  }
  return now ?: last
}

/** The whole tag, how it goes, and where they are. */
@Composable
private fun Top(kind: String, one: Individual, matter: Matter?, seen: Live.Sight?, overview: Loaded<*>) {
  val session = LocalSession.current
  val back = LocalBack.current
  // Where there is little room, these are above the tag and not beside it.
  val above = back != null && LocalRoom.current.phone
  Column(verticalArrangement = Arrangement.spacedBy(Space.m)) {
    if (above) Row(Modifier.fillMaxWidth(), Arrangement.SpaceBetween) {
      SoftIcon(Icons.Back, t("Back"), back)
      Menu(kind, one, seen, overview)
    }
    Row(Modifier.fillMaxWidth(), Arrangement.spacedBy(Space.m)) {
      if (!above && back != null) SoftIcon(Icons.Back, t("Back"), back)
      Row(Modifier.weight(1f), Arrangement.spacedBy(18.dp), Alignment.CenterVertically) {
        WholeTag(one.name)
        Column(Modifier.weight(1f), Arrangement.spacedBy(Space.xs)) {
          val where = when {
            seen != null -> session.snapshot.cameraName(seen.camera)?.let { t("Now on {camera}.", "camera" to it) }
            else -> one.last?.let { last -> t("Last seen: {when}", "when" to listOfNotNull(ago(last.at), session.snapshot.cameraName(last.camera)).joinToString(", ")) }
          } ?: t("Not seen recently")
          Text(matter?.takeIf { it.asks }?.called ?: t("Nothing special"), Modifier.semantics { heading() }, style = MaterialTheme.typography.headlineMedium)
          val since = matter?.takeIf { it.asks }?.let { t("Since {time}.", "time" to if (it.since.date == today()) clock(it.since.time) else moment(it.since)) }
          Quiet(listOfNotNull(since, where).joinToString(" "))
        }
      }
      if (!above) Menu(kind, one, seen, overview)
    }
    if (session.snapshot.kind(kind)?.recognition?.recognises == true && one.days in 1..<WELL_KNOWN) Note(
      counted(
        one.days,
        "Seen on {count} day so far. From three days on it is recognised well, also in other light.",
        "Seen on {count} days so far. From three days on it is recognised well, also in other light.",
      ),
    )
  }
}

/** A picture that goes along with them, or the last one there is. */
@Composable
private fun Following(kind: String, one: Individual, seen: Live.Sight?) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val square = Modifier.fillMaxWidth().aspectRatio(1f).clip(MaterialTheme.shapes.large)
  val camera = session.snapshot.camera(seen?.camera)
  if (seen != null && camera != null) LivePicture(
    camera, square.clickable(onClickLabel = t("Open")) { pages.go(Route.Barn(View.Camera(camera.id))) },
    marks = false, follow = seen.image to seen.box,
  ) { OnPicture { Sign(t("Follows {name}, live", "name" to one.name), live = true) } }
  else one.shown.firstOrNull()?.let { last ->
    Picture(session.api.picture(kind, last.id), null, square) { OnPicture { Sign(capital(moment(last.seen))) } }
  }
}

// ---- what there was ---------------------------------------------------------------------

/** Something on the line since the last calving, or since the first there is to tell. */
private class Point(val on: LocalDate, val called: String, val color: Color)

private const val CALVED = "Last calving"
private const val LINE = 400

@Composable
private fun Since(matters: List<Matter>, facts: List<Fact>) {
  fun fact(name: String) = facts.find { it.name == name }?.value
  val calved = fact(CALVED)?.content?.let(LocalDate.Formats.ISO::parseOrNull)
  val points = buildList {
    if (calved != null) add(Point(calved, t("Last calving"), Color.White))
    fact("Since last insemination")?.intOrNull?.let { add(Point(today().minus(DatePeriod(days = it)), t("Inseminated"), Fixed.ink)) }
    matters.filter { it.state != Matter.State.Wrong }.forEach { matter ->
      add(Point(matter.since.date, matter.called, Fixed.yellow))
      val act = matter.act
      if (act != null && matter.state == Matter.State.Done) add(Point(matter.at?.here()?.date ?: matter.last.date, act, Fixed.ink))
    }
  }.filter { it.on >= (calved ?: today().minus(DatePeriod(days = LINE))) }.distinctBy { it.on to it.called }.sortedBy { it.on }
  if (points.size < 2) return
  Section(if (calved != null) t("Since calving") else t("So far")) { TimeLine(points) }
}

/** Every point has its mark, and its words where there is room for them. */
@Composable
private fun TimeLine(points: List<Point>) = BoxWithConstraints(Modifier.fillMaxWidth().padding(top = Space.s).height(66.dp)) {
  val (mark, word) = 21.dp to 88.dp
  val span = maxOf(1, points.first().on.daysUntil(points.last().on))
  fun place(point: Point): Dp = (maxWidth - mark) * (points.first().on.daysUntil(point.on) / span.toFloat())
  Box(Modifier.offset(y = 9.dp).fillMaxWidth().height(3.dp).background(MaterialTheme.colorScheme.outlineVariant, CircleShape))
  points.forEach { Box(Modifier.offset(x = place(it)).size(mark).background(it.color, CircleShape).border(3.dp, MaterialTheme.colorScheme.onSurface, CircleShape)) }
  // The last says how it is now, and the first where it began.
  val worded = mutableListOf(points.last())
  (listOf(points.first()) + points.drop(1).dropLast(1).reversed()).forEach { point ->
    if (worded.all { (place(it) - place(point)).value.let { far -> maxOf(far, -far) } >= word.value }) worded += point
  }
  worded.forEach { point ->
    val left = (place(point) + mark / 2 - word / 2).coerceIn(0.dp, maxWidth - word)
    val align = if (point == points.first()) TextAlign.Start else if (point == points.last()) TextAlign.End else TextAlign.Center
    Column(Modifier.offset(left, 27.dp).width(word)) {
      Text(point.called, Modifier.fillMaxWidth(), textAlign = align, maxLines = 1, overflow = TextOverflow.Ellipsis, style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold))
      Text(day(point.on), Modifier.fillMaxWidth(), MaterialTheme.colorScheme.onSurfaceVariant, textAlign = align, maxLines = 1, style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Normal))
    }
  }
}

private const val FACTS = 6

/** What the connected system knows, the first of it at a glance. */
@Composable
private fun Facts(facts: List<Fact>) {
  var all by remember { mutableStateOf(false) }
  if (facts.isEmpty()) return
  Column(verticalArrangement = Arrangement.spacedBy(Space.l)) {
    BoxWithConstraints {
      val across = if (maxWidth < 340.dp) 2 else 3
      Column(verticalArrangement = Arrangement.spacedBy(Space.l)) {
        (if (all) facts else facts.take(FACTS)).chunked(across).forEach { row ->
          Row(horizontalArrangement = Arrangement.spacedBy(Space.m)) {
            row.forEach { Known(it, Modifier.weight(1f)) }
            repeat(across - row.size) { Box(Modifier.weight(1f)) }
          }
        }
      }
    }
    if (facts.size > FACTS && !all) QuietButton(t("Show everything"), { all = true })
  }
}

@Composable
private fun Known(fact: Fact, modifier: Modifier) = Column(modifier, Arrangement.spacedBy(2.dp)) {
  val style = MaterialTheme.typography.headlineMedium
  Text(value(fact), maxLines = 1, overflow = TextOverflow.Ellipsis, autoSize = TextAutoSize.StepBased(18.sp, style.fontSize, 1.sp), style = style)
  Text(name(fact), color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall)
}

private const val RECORDED = 5

@Composable
private fun Recorded(kind: String, name: String) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val filter = Filter(kind = kind, individual = name)
  val items = listed(filter).items.orEmpty()
  val names = categoryNames()
  if (items.isNotEmpty()) Section(t("Recordings"), action = { if (items.size > RECORDED) QuietButton(t("All"), { pages.go(Route.Recordings(filter)) }) }) {
    Column {
      items.take(RECORDED).forEach { recording ->
        HorizontalDivider()
        Row(
          Modifier.fillMaxWidth().clickable { pages.go(Route.Barn(View.Moment(recording.id))) }.heightIn(min = 58.dp).padding(vertical = Space.s),
          Arrangement.spacedBy(14.dp), Alignment.CenterVertically,
        ) {
          Column(Modifier.weight(1f)) {
            Text(names.of(recording), maxLines = 1, overflow = TextOverflow.Ellipsis, style = MaterialTheme.typography.bodyMedium)
            Text(
              listOfNotNull(capital(moment(recording.start)), session.snapshot.cameraName(recording.camera)).joinToString(", "),
              maxLines = 1, overflow = TextOverflow.Ellipsis, color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall.even,
            )
          }
          Picture(recording.picture?.let { session.api.media(recording, it) }, null, Modifier.size(64.dp, 42.dp).clip(MaterialTheme.shapes.extraSmall))
        }
      }
    }
  }
}

/** The pictures they are recognised by, each a tap away from saying that it is somebody else. */
@Composable
private fun Portraits(kind: String, one: Individual) {
  val api = LocalSession.current.api
  var naming by remember { mutableStateOf<Seen?>(null) }
  Section(t("The cameras know {name} by these", "name" to one.name), t("Tap a picture that does not belong here.")) {
    Column(verticalArrangement = Arrangement.spacedBy(Space.s)) {
      one.shown.chunked(4).forEach { row ->
        Row(horizontalArrangement = Arrangement.spacedBy(Space.s)) {
          row.forEach { sighting ->
            Picture(
              api.picture(kind, sighting.id), t("Seen {day}", "day" to day(sighting.seen.here().date)),
              Modifier.weight(1f).aspectRatio(1f).clip(MaterialTheme.shapes.small).clickable { naming = Shown(sighting.id, one.name) },
            )
          }
          repeat(4 - row.size) { Box(Modifier.weight(1f)) }
        }
      }
    }
    val more = one.sightings.size - one.shown.size
    if (more > 0) Quiet(counted(more, "And {count} more time that it was seen.", "And {count} more times that it was seen."))
  }
  naming?.let { NamingSheet(kind, it) { naming = null } }
}

// ---- their name -------------------------------------------------------------------------

@Composable
private fun Menu(kind: String, one: Individual, seen: Live.Sight?, overview: Loaded<*>) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val work = rememberWork()
  var naming by remember { mutableStateOf<Seen?>(null) }
  var renaming by remember { mutableStateOf(false) }
  var removing by remember { mutableStateOf(false) }
  val called = session.snapshot.kind(kind).called(one.name)
  val choices = listOfNotNull(
    seen?.box?.identity?.let { t("This is somebody else") to { naming = it } },
    (t("Give another name") to { renaming = true }).takeIf { one.sightings.isNotEmpty() },
    (t("Forget") to { removing = true }).takeIf { one.sightings.isNotEmpty() },
  )
  if (choices.isNotEmpty()) MoreMenu(*choices.toTypedArray())
  naming?.let { NamingSheet(kind, it) { naming = null } }
  if (renaming) Rename(kind, one) { renamed ->
    renaming = false
    if (renamed != null) {
      overview.reload()
      pages.go(Route.One(kind, renamed))
    }
  }
  if (removing) Ask(
    t("Forget {name}?", "name" to called), t("The name and all its pictures are deleted permanently."), t("Forget"),
    onYes = {
      work.start {
        session.api.removeIndividual(kind, one.name)
        removing = false
        overview.reload()
        pages.back()
      }
    },
    onNo = { removing = false },
    busy = work.busy,
  )
}

/** Another name for all its pictures. One that somebody has already makes them the same. */
@Composable
private fun Rename(id: String, one: Individual, onClose: (String?) -> Unit) {
  val session = LocalSession.current
  val kind = session.snapshot.kind(id)
  val names = overview(id).value?.individuals.orEmpty().map { it.name }
  val work = rememberWork()
  var typed by remember { mutableStateOf("") }
  val same = names.find { it.equals(typed.trim(), ignoreCase = true) && it != one.name }
  fun save() = work.start { onClose(session.api.name(id, Naming(one.sightings, typed.trim())).name) }
  Over(
    t("Another name for {name}", "name" to kind.called(one.name)),
    { onClose(null) },
    detail = if (one.provided) t("Another system uses this name too, so it may come back.") else null,
  ) {
    NameField(t("Name or number"), typed, { typed = it }, if (typed.isBlank()) emptyList() else names - one.name, ::save)
    if (same != null) Note(t("{name} already exists. They are merged, with the pictures of both.", "name" to kind.called(same)), Tone.Warning)
    ProblemNote(work.problem)
    Buttons {
      MainButton(if (same == null) t("Save") else t("Merge"), ::save, busy = work.busy, enabled = typed.isNotBlank())
      QuietButton(t("Cancel"), { onClose(null) })
    }
  }
}
