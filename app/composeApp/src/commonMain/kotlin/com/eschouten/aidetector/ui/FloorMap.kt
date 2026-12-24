// The floor that more cameras see, from above, with who is where on it now.
package com.eschouten.aidetector.ui

import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.animateOffsetAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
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
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.RoundRect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.rotateRad
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.layout
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.api.Floor
import com.eschouten.aidetector.api.LiveIdentity
import com.eschouten.aidetector.api.Point
import com.eschouten.aidetector.app.Facings
import com.eschouten.aidetector.app.Whereabouts
import com.eschouten.aidetector.app.everybody
import com.eschouten.aidetector.app.floor
import com.eschouten.aidetector.texts.t
import kotlinx.coroutines.delay

/** Everybody moves on in one go, and takes as long as it is until the next time. */
private const val STEP = 1_000

@Composable
fun FloorMap(floor: Floor, modifier: Modifier = Modifier, chosen: Set<String> = emptySet(), onSeen: (LiveIdentity) -> Unit, onCamera: (String) -> Unit) {
  val session = LocalSession.current
  val live = session.live
  floor.cameras.keys.forEach { key(it) { live.Look(it, frames = true, pictures = false) } }
  var everybody by remember { mutableStateOf(emptyList<Whereabouts>()) }
  var exits by remember { mutableStateOf(emptyMap<String, Point>()) }
  LaunchedEffect(floor) {
    val facings = Facings()
    while (true) {
      everybody = floor.everybody(live::frames).map { facings.of(it, floor.size) }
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
      Picture(
        session.api.picture(floor), t("The floor that these cameras see, from above"),
        Modifier.fillMaxSize().alpha(0.75f), ContentScale.FillBounds,
      )
      exits.forEach { (name, at) -> key(name) { Sign(name, Icons.Exit, Modifier.middleAt(at, floor, this)) } }
      floor.cameras.forEach { (id, camera) ->
        val name = session.snapshot.camera(id)?.name ?: return@forEach
        Sign(name, Icons.LiveFilled, Modifier.middleAt(Point(camera.view.x, camera.view.y), floor, this).clip(CircleShape).clickable { onCamera(id) })
      }
      // Who is looked for lies on top, and stands out from the others.
      val (others, sought) = everybody.partition { it.box.identity?.sighting !in chosen }
      others.forEach { key(it.key) { Somebody(it, floor, onSeen, faded = sought.isNotEmpty()) } }
      sought.forEach { key(it.key) { Somebody(it, floor, onSeen, chosen = true) } }
    }
  }
}

/** Puts the middle of something at a place on the floor, or as near as it is whole. */
private fun Modifier.middleAt(at: Point, floor: Floor, on: BoxWithConstraintsScope): Modifier =
  middleAt { Offset((at.x / floor.width).toFloat() * on.constraints.maxWidth, (at.y / floor.height).toFloat() * on.constraints.maxHeight) }

private fun Modifier.middleAt(at: () -> Offset) = layout { measurable, constraints ->
  val placeable = measurable.measure(constraints.copy(minWidth = 0, minHeight = 0))
  layout(0, 0) {
    val (x, y) = at()
    fun within(middle: Float, its: Int, all: Int) = (middle.toInt() - its / 2).coerceIn(0, maxOf(0, all - its))
    placeable.place(IntOffset(within(x, placeable.width, constraints.maxWidth), within(y, placeable.height, constraints.maxHeight)))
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

@Composable
private fun BoxWithConstraintsScope.Somebody(
  who: Whereabouts, floor: Floor, onSeen: (LiveIdentity) -> Unit, chosen: Boolean = false, faded: Boolean = false,
) {
  val pace = tween<Offset>(STEP, easing = LinearEasing)
  val scale = constraints.maxWidth / floor.width.toFloat()
  val at by animateOffsetAsState(Offset(who.at.x.toFloat(), who.at.y.toFloat()) * scale, pace)
  val facing by animateFloatAsState(who.facing?.toFloat() ?: 0f, tween(STEP, easing = LinearEasing))
  val identity = who.box.identity
  val (ring, thick) = if (chosen) Color.White to 3.dp else Color.Black.copy(alpha = 0.6f) to 1.5.dp
  val name = who.name
  val size = maxOf(44.dp, maxWidth * (floor.size * 1.5 / floor.width).toFloat())
  Box(
    Modifier.middleAt { at }.size(size).alpha(if (faded) 0.45f else 1f).clip(CircleShape)
      .clickable(MutableInteractionSource(), null, identity != null, identity?.label ?: t("Unknown"), Role.Button) { identity?.let(onSeen) },
    Alignment.Center,
  ) {
    Canvas(Modifier.fillMaxSize()) {
      if (name == null) {
        drawCircle(Color.White.copy(alpha = 0.85f), 5.dp.toPx())
        drawCircle(ring, 5.dp.toPx(), style = Stroke(thick.toPx()))
      } else {
        // As long as it is on the floor, seen from above: a body with a head in front.
        val long = maxOf(30.dp.toPx(), (floor.size * scale).toFloat())
        val body = Path().apply {
          if (who.facing == null) addOval(Rect(center, long * 0.3f))
          else {
            addRoundRect(RoundRect(Rect(center - Offset(long * 0.5f, long * 0.18f), Size(long * 0.76f, long * 0.36f)), CornerRadius(long * 0.16f)))
            addOval(Rect(center + Offset(long * 0.22f, -long * 0.09f), Size(long * 0.3f, long * 0.18f)))
          }
        }
        rotateRad(facing) {
          drawPath(body, colorOf(name))
          drawPath(body, ring, style = Stroke(thick.toPx()))
        }
      }
    }
    if (name != null) Text(name, color = Color.White, fontWeight = FontWeight.Bold, maxLines = 1, softWrap = false, style = MaterialTheme.typography.labelMedium)
  }
}

/** Always the same for a name, so that one can follow somebody with the eyes. */
fun colorOf(name: String): Color = Color.hsl((name.hashCode() % 360 + 360) % 360f, 0.45f, 0.5f)
