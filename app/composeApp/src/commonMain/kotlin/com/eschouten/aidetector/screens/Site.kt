// What the cameras show and what they recorded, in one place: a camera, the floor from above or a
// moment, large, with the others below it.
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
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyRow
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
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.layout.Layout
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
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
import com.eschouten.aidetector.api.Recording
import com.eschouten.aidetector.api.Snapshot
import com.eschouten.aidetector.api.Task
import com.eschouten.aidetector.api.TaskChoice
import com.eschouten.aidetector.app.Listed
import com.eschouten.aidetector.texts.capital
import com.eschouten.aidetector.texts.clock
import com.eschouten.aidetector.texts.counted
import com.eschouten.aidetector.texts.moment
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.texts.today
import com.eschouten.aidetector.texts.weekday
import com.eschouten.aidetector.ui.Card
import com.eschouten.aidetector.ui.Empty
import com.eschouten.aidetector.ui.FloorMap
import com.eschouten.aidetector.ui.Glyph
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.Inside
import com.eschouten.aidetector.ui.LivePicture
import com.eschouten.aidetector.ui.LocalBack
import com.eschouten.aidetector.ui.LocalRoom
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.MainButton
import com.eschouten.aidetector.ui.Note
import com.eschouten.aidetector.ui.PageWidth
import com.eschouten.aidetector.ui.Picture
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.SideButton
import com.eschouten.aidetector.ui.Sign
import com.eschouten.aidetector.ui.SoftIcon
import com.eschouten.aidetector.ui.Space
import com.eschouten.aidetector.ui.Toggle
import com.eschouten.aidetector.ui.Toggles
import com.eschouten.aidetector.ui.Tone
import com.eschouten.aidetector.ui.loaded
import com.eschouten.aidetector.ui.margin
import com.eschouten.aidetector.ui.rememberWork

@Composable
fun SitePart(asked: View?) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val cameras = session.snapshot.cameras
  if (cameras.isEmpty()) return Empty(Icons.Live, t("No cameras yet"), t("Add a camera to see it here, and choose what to look for on it.")) {
    MainButton(t("Add a camera"), { pages.go(Route.Setup(SetupStep.Cameras)) }, icon = Icons.Add)
  }
  val view = asked ?: View.Camera(cameras.first().id)
  // The moments are those of the list that this one was opened from, or else all there are.
  val listed = listed(pages.open.filterIsInstance<Route.Recordings>().lastOrNull()?.filter ?: Filter())
  val floors = loaded("floors", session.revisions?.individuals) { session.api.floors() }.value.orEmpty()
  var naming by remember { mutableStateOf<LiveIdentity?>(null) }
  fun see(seen: LiveIdentity) {
    val name = seen.name
    if (name == null) naming = seen else pages.go(Route.One(seen.kind, name))
  }
  Box(Modifier.fillMaxSize().verticalScroll(rememberScrollState()), Alignment.TopCenter) {
    Column(
      Modifier.widthIn(max = PageWidth.media + margin * 2).fillMaxWidth().padding(top = if (LocalRoom.current.phone) 20.dp else 28.dp, bottom = 40.dp),
      Arrangement.spacedBy(18.dp),
    ) {
      when (view) {
        is View.Camera -> when (val camera = session.snapshot.camera(view.id)) {
          null -> Head(t("Camera"), t("It was removed."))
          else -> Now(camera, naming?.sighting, ::see)
        }
        View.Plan -> {
          Head(t("Floor plan"), floors.flatMap { it.cameras.keys }.mapNotNull(session.snapshot::cameraName).joinToString())
          Large { floors.forEach { FloorMap(it, large().heightIn(max = 620.dp), setOfNotNull(naming?.sighting), onSeen = ::see) { id -> pages.go(Route.Site(View.Camera(id))) } } }
        }
        is View.Moment -> MomentView(view.recording, listed)
      }
      Strip(view, listed)
      Tiles(view, floors)
    }
  }
  naming?.let { NamingSheet(it.kind, it) { naming = null } }
}

/** What one looks at, and what there is to say of that. What can be done stands beside it, or under it
 *  where a long word needs the room. */
@Composable
fun Head(title: String, about: String?, actions: @Composable () -> Unit = {}) = Row(
  Modifier.fillMaxWidth().padding(horizontal = margin), Arrangement.spacedBy(Space.m), Alignment.CenterVertically,
) {
  LocalBack.current?.let { SoftIcon(Icons.Back, t("Back"), it) }
  Layout(
    listOf({
      Column(verticalArrangement = Arrangement.spacedBy(Space.xs)) {
        Text(title, Modifier.semantics { heading() }, maxLines = 2, overflow = TextOverflow.Ellipsis, style = MaterialTheme.typography.headlineLarge)
        if (!about.isNullOrEmpty()) Quiet(about)
      }
    }, { Row { actions() } }),
    Modifier.weight(1f),
  ) { (words, buttons), constraints ->
    val loose = constraints.copy(minWidth = 0)
    val button = buttons.single().measure(loose)
    val room = constraints.maxWidth - button.width - Space.m.roundToPx()
    val beside = button.width == 0 || words.single().minIntrinsicWidth(constraints.maxHeight) <= room
    val word = words.single().measure(if (beside) loose.copy(maxWidth = maxOf(0, room)) else loose)
    val below = word.height + Space.m.roundToPx()
    val height = if (beside) maxOf(word.height, button.height) else below + button.height
    layout(constraints.maxWidth, height) {
      word.placeRelative(0, if (beside) (height - word.height) / 2 else 0)
      if (beside) button.placeRelative(constraints.maxWidth - button.width, (height - button.height) / 2) else button.placeRelative(0, below)
    }
  }
}

/** From one side of a phone to the other, and a picture among the others elsewhere. */
@Composable
fun large(): Modifier = if (LocalRoom.current.phone) Modifier.fillMaxWidth() else Modifier.fillMaxWidth().clip(MaterialTheme.shapes.large)

@Composable
fun Large(content: @Composable () -> Unit) = Column(
  if (LocalRoom.current.phone) Modifier else Modifier.padding(horizontal = margin), Arrangement.spacedBy(Space.m),
) { content() }

// ---- a camera now -----------------------------------------------------------------------

@Composable
private fun Now(camera: Camera, chosen: String?, onSeen: (LiveIdentity) -> Unit) {
  val session = LocalSession.current
  var open by remember(camera.id) { mutableStateOf(false) }
  Head(camera.name, about(camera)) {
    val looks = session.snapshot.looksFor(camera)
    SideButton(
      if (looks.isEmpty()) t("Only live") else t("Looks for: {what}", "what" to looks.joinToString()),
      { open = !open }, Modifier.widthIn(max = 220.dp),
    )
  }
  if (open) Box(Modifier.padding(horizontal = margin)) { LooksFor(camera) }
  Large {
    LivePicture(camera, large(), whole = true, chosen = setOfNotNull(chosen), onSeen = onSeen) { OnPicture { Sign(t("Live"), live = true) } }
  }
  val concerns = concerns(session.status, session.snapshot).filter { it.camera == camera.id }
  concerns.forEach { Note(it.text, Tone.Warning, Modifier.padding(horizontal = margin)) }
}

/** Who asks for a person there, or else how many are in view and how it goes. */
@Composable
private fun about(camera: Camera): String {
  val session = LocalSession.current
  val matter = attention().value?.now?.firstOrNull { it.go && it.latest.camera == camera.id }
  if (matter != null) return listOf(matter.who.joinToString { it.name }, matter.called).filter { it.isNotEmpty() }.joinToString(": ")
  val (tone, words) = health(camera, session.status)
  val seen = session.live.frames(camera.id).flatMap { it.boxes }.mapNotNull { it.identity?.kind }
  val kind = seen.distinct().singleOrNull()?.let(session.snapshot::kind)
  return if (tone == Tone.Good && kind != null) counted(seen.size, "{count} {what} in view", "{count} {what} in view", "what" to kind.word(seen.size)) else words
}

private fun Kind.word(count: Int) = if (count == 1) one else many

/** What a camera looks for, by the names of its detectors, or else whom it tells apart. */
private fun Snapshot.looksFor(camera: Camera): List<String> = detectorsOf(camera).map { it.name }.ifEmpty { kindsOn(camera).map { it.many } }

/** What this camera looks for, to change it here. */
@Composable
private fun LooksFor(camera: Camera) = Card {
  val session = LocalSession.current
  val snapshot = session.snapshot
  val pages = LocalPages.current
  val work = rememberWork()
  fun set(task: Task, on: Boolean) = work.start {
    val cameras = if (on) task.cameras + camera.id else task.cameras - camera.id
    session.take(session.api.choose(listOf(TaskChoice(task.preset, task.recognises, cameras))))
  }
  Inside {
    Text(t("What does this camera look for?"), Modifier.semantics { heading() }, style = MaterialTheme.typography.titleMedium)
    Toggles {
      snapshot.tasks.forEach { task -> Toggle(snapshot.called(task), camera.id in task.cameras, { set(task, it) }, enabled = !work.busy) }
      snapshot.kinds.forEach { kind ->
        val reading = kind.recognition?.reading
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

/** The last that was recorded, on whichever camera, after what is there now. */
@Composable
private fun Strip(view: View, listed: Listed) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val items = listed.items.orEmpty()
  if (items.isEmpty()) return
  val chosen = items.indexOfFirst { (view as? View.Moment)?.recording == it.id }
  val state = rememberLazyListState()
  LaunchedEffect(chosen) { if (chosen >= 0) state.animateScrollToItem(chosen) }
  val names = categoryNames()
  val camera = when (view) {
    is View.Camera -> view.id
    is View.Moment -> items.getOrNull(chosen)?.camera
    View.Plan -> null
  }?.let(session.snapshot::camera) ?: session.snapshot.cameras.first()
  LazyRow(Modifier.fillMaxWidth(), state, PaddingValues(horizontal = margin), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
    item("now") {
      val now = view is View.Camera
      Thing(t("Now"), t("Live"), now, { pages.go(Route.Site(View.Camera(camera.id))) }) { LivePicture(camera, it, marks = false) }
    }
    itemsIndexed(items, { _, it -> it.id }) { index, recording ->
      LaunchedEffect(Unit) { if (index > items.size - 6) listed.more() }
      val who = recording.individuals.orEmpty().mapNotNull { it.label }.joinToString().ifEmpty { null }
      Thing(at(recording), who ?: names.of(recording), index == chosen, { pages.go(Route.Site(View.Moment(recording.id))) }) {
        Picture(recording.picture?.let { file -> session.api.media(recording, file) }, null, it)
      }
    }
  }
}

/** 13:40, or on another day Wed 13:40 */
private fun at(recording: Recording): String = recording.start.run { if (date == today()) clock(time) else "${capital(weekday(date))} ${clock(time)}" }

@Composable
private fun Thing(title: String, about: String, chosen: Boolean, onClick: () -> Unit, picture: @Composable (Modifier) -> Unit) = Column(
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

// ---- the others -------------------------------------------------------------------------

/** Every camera, and the floor when more of them see it. */
@Composable
private fun Tiles(view: View, floors: List<Floor>) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val busy = attention().value?.now.orEmpty().filter(Matter::go).mapNotNull { it.latest.camera }
  val tiles = buildList<@Composable (Modifier) -> Unit> {
    session.snapshot.cameras.forEach { camera ->
      add { modifier ->
        key(camera.id) {
          val (tone, words) = health(camera, session.status)
          val name = if (tone == Tone.Bad) "${camera.name}: $words" else camera.name
          Tile(name, view == View.Camera(camera.id), modifier, camera.id in busy, { pages.go(Route.Site(View.Camera(camera.id))) }) { LivePicture(camera, it, marks = false) }
        }
      }
    }
    floors.firstOrNull()?.let { floor ->
      add { modifier ->
        Tile(t("Floor plan"), view == View.Plan, modifier, false, { pages.go(Route.Site(View.Plan)) }) { Picture(session.api.picture(floor), null, it) }
      }
    }
    add { modifier -> Way(t("All recordings"), modifier) { pages.go(Route.Recordings()) } }
    add { modifier -> Way(t("Add a camera"), modifier) { pages.go(Route.Edit(Editable.Camera)) } }
  }
  BoxWithConstraints(Modifier.padding(horizontal = margin)) {
    val beside = ((maxWidth + Space.m) / (150.dp + Space.m)).toInt().coerceIn(2, 4)
    Column(verticalArrangement = Arrangement.spacedBy(Space.m)) {
      tiles.chunked(beside).forEach { row ->
        Row(horizontalArrangement = Arrangement.spacedBy(Space.m)) {
          row.forEach { tile -> tile(Modifier.weight(1f).aspectRatio(16f / 10)) }
          repeat(beside - row.size) { Box(Modifier.weight(1f)) }
        }
      }
    }
  }
}

@Composable
private fun Tile(name: String, chosen: Boolean, modifier: Modifier, busy: Boolean, onClick: () -> Unit, picture: @Composable (Modifier) -> Unit) = Box(
  modifier.ringed(chosen, MaterialTheme.shapes.medium).clickable(onClick = onClick).semantics { selected = chosen },
) {
  picture(Modifier.fillMaxSize())
  Box(Modifier.fillMaxSize().padding(10.dp), Alignment.BottomStart) { Sign(name, live = true.takeIf { busy }) }
}

@Composable
private fun Way(text: String, modifier: Modifier, onClick: () -> Unit) = Box(
  modifier.clip(MaterialTheme.shapes.medium).background(MaterialTheme.colorScheme.secondaryContainer).clickable(onClick = onClick).padding(Space.m), Alignment.Center,
) { Text(text, color = MaterialTheme.colorScheme.onSecondaryContainer, textAlign = TextAlign.Center, style = MaterialTheme.typography.labelLarge) }
