package com.eschouten.aidetector.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.rotateRad
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.eschouten.aidetector.api.CameraView
import com.eschouten.aidetector.api.FloorMap
import com.eschouten.aidetector.api.LiveBox
import com.eschouten.aidetector.api.LiveFrame
import com.eschouten.aidetector.api.LiveImage
import com.eschouten.aidetector.api.mapPicture
import kotlinx.coroutines.delay
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.round
import kotlin.math.sin
import kotlin.math.tan

/** Two cameras show one individual when that puts them no further apart than this, in its sizes. */
private const val SAME = 0.75

/** How far one has to go, in its sizes, to tell which way it faces. */
private const val WENT = 0.4

/** Everyone moves on in one go, this often. */
private const val STEP = 1_000L

data class Spot(val x: Double, val y: Double)

/** One individual on the map, on however many cameras it is seen: its name, or while it has none its track. */
data class Whereabouts(val key: String, val name: String?, val at: Spot, val box: LiveBox, val facing: Double? = null)

/** Where on the floor something is that a camera shows at [x], [y] in its picture, [level] metres
 *  above the floor, and how far that is from the camera; null where it looks at no floor. */
fun onMap(view: CameraView, x: Double, y: Double, image: LiveImage, level: Double): Pair<Spot, Double>? {
  val half = image.width / 2.0
  val across = (x - half) / half
  val below = (y - image.height / 2.0) / half
  val bent = min(view.bend * hypot(across, below), 1.5).takeIf { it != 0.0 } ?: 1e-6
  val straight = tan(bent) / bent / view.focal
  val (right, under) = turned(across * straight, below * straight, -view.roll)
  val down = sin(view.tilt) + cos(view.tilt) * under
  if (down <= 0) return null
  val far = (view.height - level) / down
  val ahead = cos(view.tilt) - sin(view.tilt) * under
  val (dx, dy) = turned(ahead * far, right * far, view.turn)
  return Spot(view.x + dx, view.y + dy) to far
}

private fun turned(x: Double, y: Double, angle: Double) = Pair(x * cos(angle) - y * sin(angle), x * sin(angle) + y * cos(angle))

private fun distance(a: Spot, b: Spot) = hypot(b.x - a.x, b.y - a.y)

/** Who is where on the floor now: a named individual once, between the places its cameras show it
 *  at, the nearer camera counting for more. One without a name is left out where another camera
 *  shows someone, since that is mostly the same one. */
fun whereabouts(map: FloorMap, frames: Map<String, Map<String, LiveFrame>>): List<Whereabouts> {
  class Place(val camera: String, val at: Spot, val far: Double, val box: LiveBox, val key: String)
  val seen = map.cameras.flatMap { camera ->
    frames[camera.id].orEmpty().values.flatMap { frame ->
      frame.boxes.filter { it.identity != null }.mapNotNull { box ->
        val (at, far) = onMap(camera.view, (box.x1 + box.x2) / 2.0, (box.y1 + box.y2) / 2.0, frame.image, map.level) ?: return@mapNotNull null
        if (at.x < 0 || at.y < 0 || at.x > map.width || at.y > map.height) null
        else Place(camera.id, at, far, box, "${camera.id}#${frame.detector}#${box.trackId}")
      }
    }
  }.sortedBy { it.far }
  val shown = mutableListOf<Pair<Whereabouts, Set<String>>>()
  val byName = seen.groupBy { it.box.identity?.name }
  byName.forEach { (name, places) ->
    if (name == null) return@forEach
    val weights = places.map { it.far.pow(-2) }
    val total = weights.sum()
    val x = places.indices.sumOf { places[it].at.x * weights[it] } / total
    val y = places.indices.sumOf { places[it].at.y * weights[it] } / total
    shown += Whereabouts(name, name, Spot(x, y), places.first().box) to places.map { it.camera }.toSet()
  }
  byName[null].orEmpty().forEach { place ->
    val taken = shown.any { (other, cameras) -> place.camera !in cameras && distance(other.at, place.at) < SAME * map.size }
    if (!taken) shown += Whereabouts(place.key, null, place.at, place.box) to setOf(place.camera)
  }
  return shown.map { it.first }
}

/** Which way each named one faces, by where it went since it was last asked for. */
class Facings {
  private val last = mutableMapOf<String, Pair<Spot, Double?>>()

  /** An angle clockwise from the right, or null before it went anywhere. */
  fun of(name: String, at: Spot, size: Double): Double? {
    var (from, facing) = last[name] ?: (at to null)
    if (distance(from, at) >= WENT * size) {
      val angle = atan2(at.y - from.y, at.x - from.x)
      val rounds = if (facing == null) 0.0 else (facing - angle) / (2 * kotlin.math.PI)
      facing = angle + 2 * kotlin.math.PI * round(rounds)
      from = at
    }
    last[name] = from to facing
    return facing
  }
}

/** The floor that several cameras share, seen from above, with who is where on it now. */
@Composable
fun BarnMap(map: FloorMap, tap: (LiveBox) -> Unit, modifier: Modifier = Modifier) {
  val session = LocalSession.current
  val frames by session.frames.collectAsState()
  val latest by androidx.compose.runtime.rememberUpdatedState(frames)
  var everyone by remember { mutableStateOf(emptyList<Whereabouts>()) }
  var exits by remember { mutableStateOf(emptyList<Pair<String, Spot>>()) }
  LaunchedEffect(map.cameras.map { it.id }) {
    val facings = Facings()
    while (true) {
      everyone = whereabouts(map, latest).map { one -> one.copy(facing = one.name?.let { facings.of(it, one.at, map.size) }) }
      exits = map.cameras.flatMap { camera ->
        val image = latest[camera.id]?.values?.firstOrNull()?.image ?: return@flatMap emptyList()
        camera.exits.mapNotNull { exit ->
          onMap(camera.view, exit.at[0] * image.width, exit.at[1] * image.height, image, map.level)?.let { exit.name to it.first }
        }
      }.distinctBy { it.first }
      delay(STEP)
    }
  }
  val measurer = rememberTextMeasurer()
  val ratio = (map.width / map.height).toFloat()
  BoxWithConstraints(modifier.fillMaxWidth().heightIn(max = 520.dp).clip(RoundedCornerShape(12.dp)).background(Color(0xFF101310))) {
    Box(Modifier.aspectRatio(ratio, matchHeightConstraintsFirst = maxWidth / maxHeight > ratio)) {
      RemoteImage("${api.mapPicture(map.kind, map.picture)}?drawn=${map.drawn}", w("map.picture", "The floor these cameras see, from above"),
        Modifier.fillMaxSize().alpha(0.7f), ContentScale.FillBounds)
      Canvas(Modifier.fillMaxSize().pointerInput(everyone) {
        detectTapGestures { at ->
          val scale = size.width / map.width
          everyone.filter { it.box.identity != null }
            .minByOrNull { hypot(it.at.x * scale - at.x, it.at.y * scale - at.y) }
            ?.takeIf { hypot(it.at.x * scale - at.x, it.at.y * scale - at.y) < 32.dp.toPx() }
            ?.let { tap(it.box) }
        }
      }) {
        val scale = (size.width / map.width).toFloat()
        fun point(spot: Spot) = Offset(spot.x.toFloat() * scale, spot.y.toFloat() * scale)
        fun sign(text: String, at: Offset) {
          val measured = measurer.measure(text, TextStyle(color = Color.White, fontSize = 11.sp))
          val topLeft = at - Offset(measured.size.width / 2f + 6f, measured.size.height / 2f + 2f)
          drawRoundRect(Color.Black.copy(alpha = 0.7f), topLeft, Size(measured.size.width + 12f, measured.size.height + 4f),
            androidx.compose.ui.geometry.CornerRadius(20f))
          drawText(measured, topLeft = topLeft + Offset(6f, 2f))
        }
        exits.forEach { (name, at) -> sign("⇥ $name", point(at)) }
        map.cameras.forEach { camera -> sign("● ${camera.name}", point(Spot(camera.view.x, camera.view.y))) }
        val body = (map.size * scale).toFloat().coerceAtLeast(14.dp.toPx())
        everyone.forEach { one ->
          val at = point(one.at)
          if (one.name == null) {
            drawCircle(Color.White.copy(alpha = 0.8f), 5.dp.toPx(), at)
            drawCircle(Color.Black.copy(alpha = 0.6f), 5.dp.toPx(), at, style = Stroke(1.dp.toPx()))
          } else {
            val colour = nameColour(one.name)
            if (one.facing == null) drawCircle(colour, body * 0.35f, at)
            else rotateRad(one.facing.toFloat(), at) {
              drawRoundRect(colour, at - Offset(body * 0.46f, body * 0.16f), Size(body * 0.74f, body * 0.32f),
                androidx.compose.ui.geometry.CornerRadius(body * 0.14f))
              drawOval(colour, at + Offset(body * 0.2f, -body * 0.07f), Size(body * 0.27f, body * 0.14f))
            }
            val text = measurer.measure(one.name, TextStyle(color = Color.White, fontSize = 12.sp, fontWeight = FontWeight.Bold))
            drawText(text, topLeft = at - Offset(text.size.width / 2f, text.size.height / 2f))
          }
        }
      }
    }
  }
}

/** The same colour for a name everywhere it shows. */
fun nameColour(name: String): Color {
  val hue = (name.fold(7) { hash, c -> hash * 31 + c.code } and 0x7fffffff) % 360
  return Color.hsl(hue.toFloat(), 0.55f, 0.6f)
}
