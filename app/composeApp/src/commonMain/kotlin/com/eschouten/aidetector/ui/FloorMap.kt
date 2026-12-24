// The floor that more cameras see, from above, with who is where on it now.
package com.eschouten.aidetector.ui

import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.animateOffsetAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.BoxWithConstraintsScope
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.shape.CircleShape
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
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.RoundRect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.layout
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.eschouten.aidetector.api.Floor
import com.eschouten.aidetector.api.LiveIdentity
import com.eschouten.aidetector.api.Point
import com.eschouten.aidetector.app.Whereabouts
import com.eschouten.aidetector.app.everybody
import com.eschouten.aidetector.app.floor
import com.eschouten.aidetector.texts.t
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
  Box(modifier.background(Fixed.empty), Alignment.Center) {
    BoxWithConstraints(Modifier.aspectRatio((floor.width / floor.height).toFloat())) {
      val moving = moving(everybody, floor, chosen, alone)
      Marks({ moving.map { it() } }, everybody.mapNotNull { it.box.identity?.label }.joinToString(), chosen, onSeen, Modifier.fillMaxSize()) {
        Picture(
          session.api.picture(floor), t("The floor that these cameras see, from above"),
          Modifier.fillMaxSize().alpha(0.75f), ContentScale.FillBounds,
        )
        exits.forEach { (name, at) -> key(name) { Sign(name, Modifier.middleAt(at, floor), Icons.Exit) } }
        floor.cameras.forEach { (id, camera) ->
          val name = session.snapshot.camera(id)?.name ?: return@forEach
          Sign(name, Modifier.middleAt(Point(camera.view.x, camera.view.y), floor).clip(CircleShape).clickable { onCamera(id) }, Icons.LiveFilled)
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

/** Everybody on the way to where they are now. */
@Composable
private fun BoxWithConstraintsScope.moving(everybody: List<Whereabouts>, floor: Floor, chosen: Set<String>, alone: Boolean): List<() -> Mark> {
  val size = Size(constraints.maxWidth.toFloat(), constraints.maxHeight.toFloat())
  // There are more of them than on a picture of one camera, so their tags are small.
  val tags = rememberTags(18.sp)
  val (between, edge) = with(LocalDensity.current) { 1.dp.toPx() to 3.dp.toPx() }
  fun Whereabouts.isChosen() = box.identity?.sighting in chosen
  // The chosen ones lie on top. The others stay in one order, so that they make way in the same one.
  val shown = everybody.sortedWith(compareBy({ it.isChosen() }, { it.key }))
  val quiet = alone && shown.any { it.isChosen() }
  val marks = shown.map { who ->
    val place = Offset((who.at.x / floor.width).toFloat() * size.width, (who.at.y / floor.height).toFloat() * size.height)
    Mark(who.box.identity, place, if (quiet && !who.isChosen()) null else tags.of(who.box.identity))
  }
  val places = apart(marks, size, between)
  val pace = tween<Offset>(STEP, easing = LinearEasing)
  return shown.indices.map { index ->
    key(shown[index].key) {
      val at by animateOffsetAsState(places[index].at, pace)
      val now = {
        val mark = places[index].copy(at = at)
        mark.copy(around = Path().apply { addRoundRect(RoundRect(mark.place.inflate(edge), CornerRadius(edge * 2))) })
      }
      now
    }
  }
}
