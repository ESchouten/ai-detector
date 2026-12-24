// The floor that more cameras see, from above, with who is where on it now.
package com.eschouten.aidetector.ui

import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.animateOffsetAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.BoxWithConstraintsScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Icon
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
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.layout
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.api.Floor
import com.eschouten.aidetector.api.LiveIdentity
import com.eschouten.aidetector.api.Point
import com.eschouten.aidetector.app.Whereabouts
import com.eschouten.aidetector.app.everybody
import com.eschouten.aidetector.app.floor
import com.eschouten.aidetector.texts.t
import kotlin.math.abs
import kotlin.math.min
import kotlinx.coroutines.delay

/** Everybody moves on in one go, and takes as long as it is until the next time. */
private const val STEP = 1_000

/** Around the [chosen] sightings is a line, and where they are looked for they are the only ones with
 *  their names there: [alone]. */
@Composable
fun FloorMap(
  floor: Floor, modifier: Modifier = Modifier, chosen: Set<String> = emptySet(), alone: Boolean = false,
  onSeen: (LiveIdentity) -> Unit, onCamera: (String) -> Unit,
) {
  val session = LocalSession.current
  val live = session.live
  floor.cameras.keys.forEach { key(it) { live.Look(it, frames = true, pictures = false) } }
  var everybody by remember { mutableStateOf(emptyList<Whereabouts>()) }
  var exits by remember { mutableStateOf(emptyMap<String, Point>()) }
  LaunchedEffect(floor) {
    while (true) {
      everybody = floor.everybody(live::frames)
      // An exit is told in fractions of a picture, whose size only what is seen on it says.
      exits = floor.cameras.flatMap { (camera, on) ->
        val image = live.frames(camera).firstOrNull()?.image ?: return@flatMap emptyList()
        on.exits.mapNotNull { exit ->
          on.view.floor(Point(exit.at.x * image.width, exit.at.y * image.height), image, floor.level)?.let { exit.name to it.first }
        }
      }.toMap()
      delay(STEP.toLong())
    }
  }
  Box(modifier.background(OnPicture.empty), Alignment.Center) {
    BoxWithConstraints(Modifier.aspectRatio((floor.width / floor.height).toFloat())) {
      val moving = moving(everybody, floor, chosen, alone)
      Marks({ moving.map { it() } }, everybody.mapNotNull { it.box.identity?.label }.joinToString(), large = true, chosen, onSeen, Modifier.fillMaxSize()) {
        Picture(
          session.api.picture(floor), t("The floor that these cameras see, from above"),
          Modifier.fillMaxSize().alpha(0.75f), ContentScale.FillBounds,
        )
        exits.forEach { (name, at) -> key(name) { Sign(name, Icons.Exit, Modifier.middleAt(at, floor)) } }
        floor.cameras.forEach { (id, camera) ->
          val name = session.snapshot.camera(id)?.name ?: return@forEach
          Sign(name, Icons.LiveFilled, Modifier.middleAt(Point(camera.view.x, camera.view.y), floor).clip(CircleShape).clickable { onCamera(id) })
        }
      }
    }
  }
}

/** Puts the middle of something at a place on the floor, or as near as it is whole. */
private fun Modifier.middleAt(at: Point, floor: Floor) = layout { measurable, constraints ->
  val placeable = measurable.measure(constraints.copy(minWidth = 0, minHeight = 0))
  layout(0, 0) {
    fun within(part: Double, its: Int, all: Int) = ((part * all).toInt() - its / 2).coerceIn(0, maxOf(0, all - its))
    placeable.place(within(at.x / floor.width, placeable.width, constraints.maxWidth), within(at.y / floor.height, placeable.height, constraints.maxHeight))
  }
}

@Composable
private fun Sign(text: String, icon: ImageVector, modifier: Modifier) = Row(
  modifier.background(Color.Black.copy(alpha = 0.7f), CircleShape).padding(horizontal = 7.dp, vertical = 3.dp),
  Arrangement.spacedBy(Space.xs),
  Alignment.CenterVertically,
) {
  Icon(icon, null, Modifier.size(14.dp), Color.White)
  Text(text, color = Color.White, style = MaterialTheme.typography.labelSmall)
}

/** Everybody on the way to where they are now. */
@Composable
private fun BoxWithConstraintsScope.moving(everybody: List<Whereabouts>, floor: Floor, chosen: Set<String>, alone: Boolean): List<() -> Mark> {
  val size = Size(constraints.maxWidth.toFloat(), constraints.maxHeight.toFloat())
  // There are more of them than on a picture of one camera, so their names are small.
  val density = LocalDensity.current
  val marker = Marker(small = true, rememberTextMeasurer(cacheSize = 64), markFont(), density)
  val between = with(density) { 1.dp.toPx() }
  fun Whereabouts.isChosen() = box.identity?.sighting in chosen
  // The chosen ones lie on top. The others stay in one order, so that they make way in the same one.
  val shown = everybody.sortedWith(compareBy({ it.isChosen() }, { it.key }))
  val quiet = alone && shown.any { it.isChosen() }
  val marks = shown.map { who ->
    val place = Offset((who.at.x / floor.width).toFloat() * size.width, (who.at.y / floor.height).toFloat() * size.height)
    marker.on(who.box.identity, place).let { if (quiet && !who.isChosen()) it.copy(pill = null) else it }
  }
  val free = apart(marks.mapNotNull { it.pill?.inflate(between) }, size).iterator()
  val places = marks.map { if (it.pill == null) it.dot else free.next().center }
  val pace = tween<Offset>(STEP, easing = LinearEasing)
  return shown.indices.map { index ->
    val mark = marks[index]
    key(shown[index].key) {
      val at by animateOffsetAsState(places[index], pace)
      val now = { mark.moved(at - mark.dot) }
      now
    }
  }
}

/** Rounds in which names that lie apart do so. A crowd without room for everybody stays as it is. */
private const val ROUNDS = 200

/** Where to draw names: on their place, or as little beside it as keeps them within [size] and from
 *  covering another. */
fun apart(names: List<Rect>, size: Size): List<Rect> {
  fun Rect.within() = Rect(Offset(left.coerceIn(0f, maxOf(0f, size.width - width)), top.coerceIn(0f, maxOf(0f, size.height - height))), this.size)
  val places = names.map { it.within() }.toMutableList()
  repeat(ROUNDS) { round ->
    var moved = false
    for (one in places.indices) for (other in 0..<one) {
      val (from, to) = places[other] to places[one]
      val (right, down) = to.center - from.center
      val across = (from.width + to.width) / 2 - abs(right)
      val along = (from.height + to.height) / 2 - abs(down)
      if (min(across, along) < 0.01f) continue
      // The shortest way, which is mostly up or down. What does not fit above each other goes beside.
      val push = if (across < along || round > ROUNDS / 2) Offset(if (right < 0) -across else across, 0f) else Offset(0f, if (down < 0) -along else along)
      // Both go half the way, or the other the rest of it at the side of the map.
      places[one] = to.translate(push / 2f).within()
      places[other] = from.translate(places[one].topLeft - to.topLeft - push).within()
      moved = true
    }
    if (!moved) return places
  }
  return places
}
