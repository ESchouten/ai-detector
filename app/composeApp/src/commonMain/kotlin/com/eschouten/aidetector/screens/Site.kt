// What the cameras show and what they recorded, in one place: all of them at a glance, or a camera, the
// floor from above or a moment, large.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CornerSize
import androidx.compose.foundation.verticalScroll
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
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.Editable
import com.eschouten.aidetector.LocalPages
import com.eschouten.aidetector.Route
import com.eschouten.aidetector.SetupStep
import com.eschouten.aidetector.View
import com.eschouten.aidetector.api.Camera
import com.eschouten.aidetector.api.Filter
import com.eschouten.aidetector.api.Floor
import com.eschouten.aidetector.api.Kind
import com.eschouten.aidetector.api.LiveIdentity
import com.eschouten.aidetector.api.Matter
import com.eschouten.aidetector.api.Snapshot
import com.eschouten.aidetector.api.Task
import com.eschouten.aidetector.app.Listed
import com.eschouten.aidetector.texts.brief
import com.eschouten.aidetector.texts.counted
import com.eschouten.aidetector.texts.moment
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.Card
import com.eschouten.aidetector.ui.Choice
import com.eschouten.aidetector.ui.Dot
import com.eschouten.aidetector.ui.Empty
import com.eschouten.aidetector.ui.Fixed
import com.eschouten.aidetector.ui.FloorMap
import com.eschouten.aidetector.ui.Glyph
import com.eschouten.aidetector.ui.Head
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.Inside
import com.eschouten.aidetector.ui.LivePicture
import com.eschouten.aidetector.ui.LocalRoom
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.MainButton
import com.eschouten.aidetector.ui.Note
import com.eschouten.aidetector.ui.PageWidth
import com.eschouten.aidetector.ui.Picture
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.QuietButton
import com.eschouten.aidetector.ui.SoftIcon
import com.eschouten.aidetector.ui.Space
import com.eschouten.aidetector.ui.Toggle
import com.eschouten.aidetector.ui.Toggles
import com.eschouten.aidetector.ui.Tone
import com.eschouten.aidetector.ui.large
import com.eschouten.aidetector.ui.loaded
import com.eschouten.aidetector.ui.margin
import com.eschouten.aidetector.ui.rememberWork
import com.eschouten.aidetector.ui.shade
import kotlin.math.ceil
import kotlin.math.sqrt

@Composable
fun SitePart(view: View?) {
  val session = LocalSession.current
  val pages = LocalPages.current
  if (session.snapshot.cameras.isEmpty()) return Empty(Icons.Live, t("No cameras yet"), t("Add a camera to see it here, and choose what to look for on it.")) {
    MainButton(t("Add a camera"), { pages.go(Route.Setup(SetupStep.Cameras)) }, icon = Icons.Add)
  }
  val floors = loaded("floors", session.revisions?.individuals) { session.api.floors() }.value.orEmpty()
  var naming by remember { mutableStateOf<LiveIdentity?>(null) }
  fun see(seen: LiveIdentity) {
    val name = seen.name
    if (name == null) naming = seen else pages.go(Route.One(seen.kind, name))
  }
  Box(Modifier.fillMaxSize().verticalScroll(rememberScrollState()), Alignment.TopCenter) {
    Column(
      Modifier.widthIn(max = PageWidth.wall + margin * 2).fillMaxWidth().padding(top = 20.dp, bottom = 40.dp),
      Arrangement.spacedBy(18.dp),
    ) {
      when (view) {
        null -> Wall(floors)
        is View.Camera -> when (val camera = session.snapshot.camera(view.id)) {
          null -> Head(t("Camera"), t("It was removed."))
          else -> Now(camera, floors, naming?.sighting, ::see)
        }
        View.Plan -> {
          Head(t("Floor plan"), floors.flatMap { it.cameras.keys }.mapNotNull(session.snapshot::cameraName).joinToString())
          Others(view, floors)
          floors.forEach { floor ->
            Box(if (LocalRoom.current.phone) Modifier else Modifier.padding(horizontal = margin)) {
              FloorMap(floor, large().heightIn(max = 620.dp), setOfNotNull(naming?.sighting), onSeen = ::see) { id -> pages.go(Route.Site(View.Camera(id))) }
            }
          }
        }
        is View.Moment -> {
          // The moments are those of the list that this one was opened from, or else all there are.
          val listed = listed(pages.open.filterIsInstance<Route.Recordings>().lastOrNull()?.filter ?: Filter())
          MomentView(view.recording, listed) { Strip(listed, it, view.recording) }
        }
      }
    }
  }
  naming?.let { NamingSheet(it.kind, it) { naming = null } }
}

/** A picture, with what there is to say of it beside it where there is room. What is [below] keeps [inset]
 *  free at its sides. */
@Composable
fun Viewer(picture: @Composable () -> Unit, about: @Composable (beside: Boolean) -> Unit, below: @Composable (inset: Dp) -> Unit) = BoxWithConstraints {
  if (maxWidth < 900.dp) Column(verticalArrangement = Arrangement.spacedBy(18.dp)) {
    Box(if (LocalRoom.current.phone) Modifier else Modifier.padding(horizontal = margin)) { picture() }
    Column(Modifier.padding(horizontal = margin), Arrangement.spacedBy(Space.m)) { about(false) }
    below(margin)
  } else Row(Modifier.padding(horizontal = margin), Arrangement.spacedBy(Space.xl)) {
    Column(Modifier.weight(1f), Arrangement.spacedBy(18.dp)) {
      picture()
      below(0.dp)
    }
    Column(Modifier.width(320.dp), Arrangement.spacedBy(Space.m)) { about(true) }
  }
}

// ---- all of them ------------------------------------------------------------------------

/** Every camera, and the floor when more of them see it, with what was recorded last. */
@Composable
private fun Wall(floors: List<Floor>) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val cameras = session.snapshot.cameras
  val watching = if (session.reachable) session.status.watched else 0
  Head(session.snapshot.site, if (watching > 0) counted(watching, "{count} camera is watching.", "{count} cameras are watching.") else session.health.title) {
    SoftIcon(Icons.Add, t("Add a camera"), { pages.go(Route.Edit(Editable.Camera)) })
  }
  val tiles = cameras.map<Camera, @Composable (Modifier) -> Unit> { camera -> { CameraTile(camera, it) } } + floors.take(1).map { floor ->
    { FloorTile(floor, it) }
  }
  BoxWithConstraints(Modifier.padding(horizontal = margin)) {
    // As square as the room is, and never so small that one does not see what goes on.
    val most = if (maxWidth < 440.dp) (if (tiles.size < 4) 1 else 2) else (maxWidth / 220.dp).toInt()
    val beside = ceil(sqrt(tiles.size.toFloat())).toInt().coerceAtMost(most)
    Column(verticalArrangement = Arrangement.spacedBy(Space.xl)) {
      tiles.chunked(beside).forEach { row ->
        Row(horizontalArrangement = Arrangement.spacedBy(Space.l)) {
          row.forEach { tile -> tile(Modifier.weight(1f)) }
          repeat(beside - row.size) { Spacer(Modifier.weight(1f)) }
        }
      }
    }
  }
  Strip(listed(Filter()), margin)
}

/** What a camera shows now, and how it goes there. */
@Composable
fun CameraTile(camera: Camera, modifier: Modifier = Modifier) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val asks = matterAt(camera) != null
  Tile(camera.name, about(camera), modifier, { Dot(if (asks) Fixed.now else health(camera, session.status).first.shade.ink) }, { pages.go(Route.Site(View.Camera(camera.id))) }) { shape ->
    // Names on a small picture would hide whom they are of.
    BoxWithConstraints { LivePicture(camera, shape, marks = maxWidth > 300.dp) }
  }
}

@Composable
private fun FloorTile(floor: Floor, modifier: Modifier) {
  val session = LocalSession.current
  val pages = LocalPages.current
  Tile(t("Floor plan"), floor.cameras.keys.mapNotNull(session.snapshot::cameraName).joinToString(), modifier, { Glyph(Icons.Plan) }, { pages.go(Route.Site(View.Plan)) }) {
    Picture(session.api.picture(floor), null, it)
  }
}

@Composable
private fun Tile(name: String, about: String, modifier: Modifier, sign: @Composable () -> Unit, onClick: () -> Unit, picture: @Composable (Modifier) -> Unit) =
  Column(modifier.clickable(onClickLabel = t("Look"), onClick = onClick), Arrangement.spacedBy(Space.s)) {
    picture(Modifier.fillMaxWidth().aspectRatio(16f / 9).clip(MaterialTheme.shapes.large))
    Column {
      Row(horizontalArrangement = Arrangement.spacedBy(Space.s), verticalAlignment = Alignment.CenterVertically) {
        sign()
        Text(name, maxLines = 1, overflow = TextOverflow.Ellipsis, style = MaterialTheme.typography.labelLarge)
      }
      Text(about, maxLines = 1, overflow = TextOverflow.Ellipsis, color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall)
    }
  }

// ---- a camera now -----------------------------------------------------------------------

@Composable
private fun Now(camera: Camera, floors: List<Floor>, chosen: String?, onSeen: (LiveIdentity) -> Unit) {
  val session = LocalSession.current
  Head(camera.name, about(camera))
  Others(View.Camera(camera.id), floors)
  Viewer({ LivePicture(camera, large(), whole = true, chosen = setOfNotNull(chosen), onSeen = onSeen) }, { beside ->
    concerns(session.status, session.snapshot).filter { it.camera == camera.id }.forEach { Note(it.text, Tone.Warning) }
    LooksFor(camera, beside)
  }) { inset -> Strip(listed(Filter(camera = camera.id)), inset) }
}

/** The other cameras and the floor plan, each a tap away. */
@Composable
private fun Others(view: View, floors: List<Floor>) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val cameras = session.snapshot.cameras
  if (cameras.size + floors.size < 2) return
  LazyRow(contentPadding = PaddingValues(horizontal = margin), horizontalArrangement = Arrangement.spacedBy(Space.s)) {
    items(cameras, { it.id }) { camera ->
      val color = if (matterAt(camera) != null) Fixed.now else health(camera, session.status).first.shade.ink
      Choice(camera.name, view == View.Camera(camera.id), { Dot(color) }) { pages.go(Route.Site(View.Camera(camera.id))) }
    }
    if (floors.isNotEmpty()) item("floor") { Choice(t("Floor plan"), view == View.Plan) { pages.go(Route.Site(View.Plan)) } }
  }
}

/** The matter for which somebody has to go to a camera now. */
@Composable
private fun matterAt(camera: Camera): Matter? = LocalAttention.current.value?.now?.firstOrNull { it.go && it.latest.camera == camera.id }

/** Who asks for a person there, or else how many are in view and how it goes. */
@Composable
private fun about(camera: Camera): String {
  val session = LocalSession.current
  session.live.Look(camera.id, frames = camera.detectors.isNotEmpty(), pictures = false)
  val matter = matterAt(camera)
  if (matter != null) return listOf(matter.who.joinToString { it.name }, matter.called).filter { it.isNotEmpty() }.joinToString(": ")
  val (tone, words) = health(camera, session.status)
  val seen = session.live.frames(camera.id).flatMap { it.boxes }.mapNotNull { it.identity?.kind }
  val kind = seen.distinct().singleOrNull()?.let(session.snapshot::kind)
  return if (tone == Tone.Good && kind != null) counted(seen.size, "{count} {what} in view", "{count} {what} in view", "what" to kind.word(seen.size)) else words
}

private fun Kind.word(count: Int) = if (count == 1) one else many

/** What a camera looks for, by the names of its detectors, or else whom it tells apart. */
private fun Snapshot.looksFor(camera: Camera): List<String> = detectorsOf(camera).map { it.name }.ifEmpty { kindsOn(camera).map { it.many } }

/** What this camera looks for, and everything to change about it: at once where there is [room]. */
@Composable
private fun LooksFor(camera: Camera, room: Boolean) = Card(Modifier.fillMaxWidth()) {
  val snapshot = LocalSession.current.snapshot
  var open by remember(camera.id, room) { mutableStateOf(room) }
  val looks = snapshot.looksFor(camera)
  Row(
    Modifier.fillMaxWidth().clickable { open = !open }.heightIn(min = 60.dp).padding(horizontal = Space.l, vertical = Space.m), Arrangement.spacedBy(Space.m), Alignment.CenterVertically,
  ) {
    Glyph(Icons.Detector)
    Text(if (looks.isEmpty()) t("Only live") else t("Looks for: {what}", "what" to looks.joinToString()), Modifier.weight(1f), style = MaterialTheme.typography.labelLarge)
    Glyph(Icons.Expand, modifier = Modifier.rotate(if (open) 180f else 0f))
  }
  if (open) Inside { Choices(camera) }
}

@Composable
private fun Choices(camera: Camera) {
  val session = LocalSession.current
  val snapshot = session.snapshot
  val pages = LocalPages.current
  val work = rememberWork()
  fun set(task: Task, on: Boolean) = work.start {
    session.take(session.api.choose(listOf(task.copy(cameras = if (on) task.cameras + camera.id else task.cameras - camera.id))))
  }
  Toggles {
    // What has nothing to do with a kind comes last.
    (snapshot.kinds + null).forEach { kind ->
      snapshot.tasks.filter { it.kind == kind?.id }.forEach { task -> Toggle(snapshot.called(task), camera.id in task.cameras, { set(task, it) }, enabled = !work.busy) }
      val reading = kind?.recognition?.reading
      if (reading != null && camera.id in kind.recognition.cameras) Toggle(t("Read their numbers"), camera.id in reading, { on ->
        work.start { session.take(session.api.readOn(kind.id, if (on) reading + camera.id else reading - camera.id)) }
      }, enabled = !work.busy)
    }
  }
  ProblemNote(work.problem)
  Column {
    snapshot.detectorsOf(camera).forEach { detector ->
      More(detector.name, t("Where in the picture, and who hears of it")) { pages.go(Route.Edit(Editable.Detector, detector.id)) }
    }
    More(t("Something else"), t("Choose from everything there is to look for")) { pages.go(Route.Edit(Editable.Detector)) }
    More(t("This camera"), t("Its name and address")) { pages.go(Route.Edit(Editable.Camera, camera.id)) }
  }
  if (camera.detectors.isNotEmpty()) LastDay(camera.id)
}

/** Leads to a page with the rest. */
@Composable
private fun More(title: String, about: String, onClick: () -> Unit) = Row(
  Modifier.fillMaxWidth().clickable(onClick = onClick).heightIn(min = 60.dp).padding(vertical = Space.s), Arrangement.spacedBy(Space.m), Alignment.CenterVertically,
) {
  Column(Modifier.weight(1f)) {
    Text(title, style = MaterialTheme.typography.labelLarge)
    Text(about, color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall)
  }
  Glyph(Icons.Next)
}

// ---- what there was ---------------------------------------------------------------------

/** Around the one that is shown large, which stands a little free of it. */
@Composable
private fun Modifier.ringed(chosen: Boolean, shape: Shape): Modifier =
  if (chosen) border(3.dp, MaterialTheme.colorScheme.onSurface, shape).padding(3.dp).border(3.dp, MaterialTheme.colorScheme.background, shape).padding(3.dp).clip(shape)
  else clip(shape)

/** The last that was recorded, or what there is around the [chosen] one. */
@Composable
fun Strip(listed: Listed, inset: Dp, chosen: String? = null) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val items = listed.items.orEmpty()
  if (items.isEmpty()) return
  val at = items.indexOfFirst { it.id == chosen }
  val state = rememberLazyListState()
  LaunchedEffect(at) { if (at >= 0) state.animateScrollToItem(at) }
  val names = categoryNames()
  Column(verticalArrangement = Arrangement.spacedBy(Space.m)) {
    Row(Modifier.fillMaxWidth().padding(horizontal = inset), verticalAlignment = Alignment.CenterVertically) {
      Text(t("Recordings"), Modifier.weight(1f).semantics { heading() }, style = MaterialTheme.typography.titleMedium)
      QuietButton(t("All"), { pages.go(Route.Recordings(listed.filter)) })
    }
    LazyRow(Modifier.fillMaxWidth(), state, PaddingValues(horizontal = inset), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
      itemsIndexed(items, { _, it -> it.id }) { index, recording ->
        LaunchedEffect(Unit) { if (index > items.size - 6) listed.more() }
        val who = if (listed.filter.individual != null) null else recording.individuals.orEmpty().mapNotNull { it.label }.joinToString().ifEmpty { null }
        Thing(brief(recording.start), who ?: session.snapshot.called(recording, names), index == at, { pages.go(Route.Site(View.Moment(recording.id))) }) {
          Picture(recording.picture?.let { file -> session.api.media(recording, file) }, null, it)
        }
      }
    }
  }
}

/** One of a row to choose from, by its picture. */
@Composable
fun Thing(title: String, about: String, chosen: Boolean, onClick: () -> Unit, picture: @Composable (Modifier) -> Unit) = Column(
  Modifier.width(104.dp).clip(MaterialTheme.shapes.small.copy(bottomStart = CornerSize(0), bottomEnd = CornerSize(0))).clickable(onClick = onClick)
    .semantics { selected = chosen },
  Arrangement.spacedBy(6.dp),
) {
  Box(Modifier.fillMaxWidth().height(66.dp).ringed(chosen, MaterialTheme.shapes.small)) { picture(Modifier.fillMaxSize()) }
  Column {
    Text(title, maxLines = 1, style = MaterialTheme.typography.labelMedium)
    Text(about, maxLines = 1, overflow = TextOverflow.Ellipsis, color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall)
  }
}
