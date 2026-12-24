// All cameras as they are now.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.SuggestionChip
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.LocalPages
import com.eschouten.aidetector.Route
import com.eschouten.aidetector.SetupStep
import com.eschouten.aidetector.api.Camera
import com.eschouten.aidetector.api.Filter
import com.eschouten.aidetector.api.Floor
import com.eschouten.aidetector.api.LiveIdentity
import com.eschouten.aidetector.texts.counted
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.Chips
import com.eschouten.aidetector.ui.Dot
import com.eschouten.aidetector.ui.Empty
import com.eschouten.aidetector.ui.FloorMap
import com.eschouten.aidetector.ui.Group
import com.eschouten.aidetector.ui.IconAction
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.Line
import com.eschouten.aidetector.ui.LivePicture
import com.eschouten.aidetector.ui.LocalPlatform
import com.eschouten.aidetector.ui.LocalRoom
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.MainButton
import com.eschouten.aidetector.ui.PageFrame
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.QuietButton
import com.eschouten.aidetector.ui.SearchField
import com.eschouten.aidetector.ui.Space
import com.eschouten.aidetector.ui.Tone
import com.eschouten.aidetector.ui.loaded
import com.eschouten.aidetector.ui.pagePadding

@Composable
fun LivePage(onMonitoring: () -> Unit) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val room = LocalRoom.current
  val cameras = session.snapshot.cameras
  val floors = loaded("floors", session.revisions?.individuals) { session.api.floors() }.value.orEmpty()
  var naming by remember { mutableStateOf<LiveIdentity?>(null) }
  var typed by rememberSaveable { mutableStateOf("") }
  // Everybody moves all the time, which only matters to who looks for one.
  val everyone = loaded("everyone", session.revisions?.individuals.takeIf { typed.isNotBlank() }) { session.api.everyone() }.value.orEmpty()
  val sought = Sought(everyone, typed)
  val search = @Composable { modifier: Modifier ->
    if (everyone.isNotEmpty()) SearchField(t("Search a name or number"), typed, { typed = it }, modifier, everyone.all { it.name.all(Char::isDigit) })
  }
  PageFrame(
    t("Live"),
    actions = {
      if (!room.wide) StatusPill(onMonitoring)
      if (!room.phone) search(Modifier.padding(horizontal = Space.s).width(300.dp))
      if (cameras.isNotEmpty()) IconAction(Icons.Time, t("The last days"), { pages.go(Route.Days) })
    },
  ) {
    if (cameras.isEmpty()) {
      Empty(Icons.Live, t("No cameras yet"), t("Add a camera to see it here, and choose what to look for on it.")) {
        MainButton(t("Add a camera"), { pages.go(Route.Setup(SetupStep.Cameras)) }, icon = Icons.Add)
      }
      return@PageFrame
    }
    Row {
      BoxWithConstraints(Modifier.weight(1f)) {
        LazyVerticalGrid(
          GridCells.Fixed(columns(cameras.size, maxWidth.value)),
          Modifier.fillMaxHeight(),
          contentPadding = pagePadding(),
          horizontalArrangement = Arrangement.spacedBy(Space.l),
          verticalArrangement = Arrangement.spacedBy(Space.l),
        ) {
          fun whole(key: String, content: @Composable () -> Unit) = item(key, { GridItemSpan(maxLineSpan) }) { content() }
          whole("note") { AlarmingNote(onMore = onMonitoring) }
          if (room.phone && everyone.isNotEmpty()) whole("search") { search(Modifier.fillMaxWidth()) }
          if (typed.isNotBlank()) whole("found") { Found(sought) { typed = it } }
          if (floors.isNotEmpty()) whole("floors") {
            val found = sought.meant.flatMap { session.live.seen(it.kind, it.name) }.map { it.identity.sighting }
            FloorPlan(floors, found.ifEmpty { listOfNotNull(naming?.sighting) }.toSet(), alone = found.isNotEmpty()) { naming = it }
          }
          if (typed.isBlank()) {
            items(cameras, { it.id }) { camera -> Tile(camera, naming?.sighting, { naming = it }) { pages.go(Route.OneCamera(camera.id)) } }
            if (!room.wide) whole("latest") { Latest() }
          }
        }
      }
      if (room.wide) Box(Modifier.width(348.dp).padding(end = Space.l)) { Latest() }
    }
  }
  naming?.let { NamingSheet(it.kind, it) { naming = null } }
}

/** As few as give every camera a picture as large as there is room for. */
private fun columns(cameras: Int, width: Float): Int = when {
  width < 640 || cameras == 1 -> 1
  cameras <= 4 -> 2
  else -> (width / 400).toInt().coerceIn(2, 4)
}

/** The floors that more cameras see, for who folds them out on this device: only a person sees whether
 *  they are right. */
@Composable
private fun FloorPlan(floors: List<Floor>, chosen: Set<String>, alone: Boolean, onSeen: (LiveIdentity) -> Unit) {
  val platform = LocalPlatform.current
  val pages = LocalPages.current
  var open by remember { mutableStateOf(platform.kept("floor plan") != null) }
  Group {
    Line(t("Floor plan"), icon = Icons.Map, onClick = {
      open = !open
      platform.keep("floor plan", "open".takeIf { open })
    }) { Icon(Icons.Expand, if (open) t("Hide") else t("Show"), Modifier.rotate(if (open) 180f else 0f)) }
    if (open) floors.forEach { floor ->
      FloorMap(floor, Modifier.fillMaxWidth().heightIn(max = 460.dp), chosen, alone, onSeen) { pages.go(Route.OneCamera(it)) }
    }
  }
}

/** A camera among the others. */
@Composable
private fun Tile(camera: Camera, chosen: String?, onSeen: (LiveIdentity) -> Unit, onOpen: () -> Unit) {
  val status = LocalSession.current.status
  val (tone, words) = health(camera, status)
  Column(verticalArrangement = Arrangement.spacedBy(Space.xs)) {
    LivePicture(
      camera, Modifier.fillMaxWidth().clip(MaterialTheme.shapes.large).clickable(onClickLabel = t("Open"), onClick = onOpen),
      chosen = setOfNotNull(chosen), onSeen = onSeen,
    ) { Caption(camera, tone, words.takeIf { tone != Tone.Good }) }
    Here(camera, onSeen)
  }
}

/** The name of a camera along the bottom of its picture, and how it goes when that is worth a word. */
@Composable
private fun BoxScope.Caption(camera: Camera, tone: Tone, words: String?) {
  val session = LocalSession.current
  Row(
    Modifier.align(Alignment.BottomStart).fillMaxWidth()
      .background(Brush.verticalGradient(listOf(Color.Transparent, Color.Black.copy(alpha = 0.72f))))
      .padding(start = Space.l, end = Space.m, top = 30.dp, bottom = Space.m),
    Arrangement.spacedBy(Space.s),
    Alignment.CenterVertically,
  ) {
    if (camera.detectors.isNotEmpty()) Dot(tone)
    Text(camera.name, color = Color.White, maxLines = 1, overflow = TextOverflow.Ellipsis, style = MaterialTheme.typography.titleSmall)
    if (words != null) Text(words, color = Color.White.copy(alpha = 0.8f), maxLines = 1, style = MaterialTheme.typography.bodySmall)
    val looksFor = session.snapshot.detectorsOf(camera).joinToString(" · ") { it.name }
    Text(
      looksFor, Modifier.weight(1f), Color.White.copy(alpha = 0.8f), maxLines = 1, overflow = TextOverflow.Ellipsis,
      textAlign = TextAlign.End, style = MaterialTheme.typography.labelSmall,
    )
  }
}

/** Who is on a camera now: each opens their own page, or asks who it is. */
@Composable
fun Here(camera: Camera, onSeen: (LiveIdentity) -> Unit, modifier: Modifier = Modifier, everyone: Boolean = false) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val seen = session.live.frames(camera.id).flatMap { it.boxes }.mapNotNull { it.identity }
  val (named, unnamed) = seen.partition { it.name != null }
  if (seen.isEmpty()) return
  Chips(modifier) {
    named.distinctBy { it.name }.sortedBy { it.name }.forEach { who ->
      val name = who.name!!
      SuggestionChip({ pages.go(Route.OneIndividual(who.kind, name)) }, { Text(session.snapshot.kind(who.kind).called(name)) }, shape = CircleShape)
    }
    if (everyone) unnamed.forEach { who ->
      SuggestionChip({ onSeen(who) }, { Text(who.label ?: t("Who is this?")) }, shape = CircleShape)
    } else if (unnamed.isNotEmpty()) {
      Quiet(counted(unnamed.size, "{count} without a name", "{count} without a name"))
    }
  }
}

/** How it goes, small enough for the top of a phone. */
@Composable
private fun StatusPill(onClick: () -> Unit) {
  val health = LocalSession.current.health
  Row(
    Modifier.clip(CircleShape).clickable(onClick = onClick).background(MaterialTheme.colorScheme.surfaceContainerHigh)
      .padding(horizontal = Space.m, vertical = Space.s),
    Arrangement.spacedBy(Space.s),
    Alignment.CenterVertically,
  ) {
    Dot(health.tone)
    Text(health.title, style = MaterialTheme.typography.labelMedium)
  }
}

/** What was recorded last. */
@Composable
private fun Latest() {
  val session = LocalSession.current
  val pages = LocalPages.current
  val room = LocalRoom.current
  val names = categoryNames()
  val listed = listed(Filter())
  val items = listed.items.orEmpty().take(if (room.wide) 12 else 6)
  Column(Modifier.padding(top = Space.xs), Arrangement.spacedBy(Space.xs)) {
    Row(verticalAlignment = Alignment.CenterVertically) {
      Text(t("Latest recordings"), Modifier.weight(1f).padding(horizontal = Space.s).semantics { heading() }, style = MaterialTheme.typography.titleMedium)
      if (items.isNotEmpty()) QuietButton(t("All"), { pages.start(Route.Recordings()) })
    }
    if (listed.items?.isEmpty() == true) {
      Quiet(if (session.snapshot.detectors.isEmpty()) t("Nothing is looked for yet.") else t("Nothing recorded yet"), Modifier.padding(Space.s))
    }
    items.forEach { recording ->
      RecordingLine(recording, names.of(recording), withDay = true) {
        if (room.both) pages.go(Route.Recordings())
        pages.go(Route.OneRecording(recording.id))
      }
    }
  }
}
