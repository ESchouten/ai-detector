// Who is where on a floor that more cameras see.
package com.eschouten.aidetector.app

import com.eschouten.aidetector.api.CameraView
import com.eschouten.aidetector.api.Floor
import com.eschouten.aidetector.api.LiveBox
import com.eschouten.aidetector.api.LiveFrame
import com.eschouten.aidetector.api.LiveImage
import com.eschouten.aidetector.api.Point
import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.round
import kotlin.math.sin
import kotlin.math.tan

/** Two cameras show the same one when that puts them no further apart than this, in its sizes. */
private const val SAME = 0.75

/** How far somebody has to go, in its sizes, to tell which way it faces. */
private const val WENT = 0.4

/** Somebody on a floor, on however many cameras it is seen. */
data class Whereabouts(
  /** Its name, or while it has none what follows it. */
  val key: String,
  val at: Point,
  /** On the nearest of those cameras. */
  val box: LiveBox,
  /** Clockwise from the right, once it is known. */
  val facing: Double? = null,
) {
  val name get() = box.identity?.name
}

private fun Point.turned(angle: Double) = Point(x * cos(angle) - y * sin(angle), x * sin(angle) + y * cos(angle))
private fun Point.from(other: Point) = hypot(x - other.x, y - other.y)

/** Where on the floor something is that a camera shows at [seen] in its picture, and how far that
 *  is from the camera. [level] is how high it is above the floor. None where it sees no floor. */
fun CameraView.floor(seen: Point, image: LiveImage, level: Double): Pair<Point, Double>? {
  val half = image.width / 2.0
  val bent = Point((seen.x - half) / half, (seen.y - image.height / 2.0) / half)
  // How far from the middle a line goes that the lens did not bend.
  val angle = min(bend * hypot(bent.x, bent.y), 1.5)
  val straight = (if (angle == 0.0) 1.0 else tan(angle) / angle) / focal
  val (right, under) = Point(bent.x * straight, bent.y * straight).turned(-roll)
  val down = sin(tilt) + cos(tilt) * under
  if (down <= 0) return null
  val far = (height - level) / down
  val (east, south) = Point((cos(tilt) - sin(tilt) * under) * far, right * far).turned(turn)
  return Point(x + east, y + south) to far
}

/** Everybody on a floor now. Who has a name is there once, between where its cameras see it, and
 *  the nearer camera counts for more. One without a name is mostly the one that another camera
 *  shows in the same place, and is then left out. */
fun Floor.everybody(frames: (camera: String) -> List<LiveFrame>): List<Whereabouts> {
  class Sight(val camera: String, val at: Point, val far: Double, val box: LiveBox, val key: String)

  val seen = cameras.flatMap { (camera, on) ->
    frames(camera).flatMap { frame ->
      frame.boxes.filter(LiveBox::followed).mapNotNull { box ->
        val middle = Point((box.x1 + box.x2) / 2.0, (box.y1 + box.y2) / 2.0)
        val (at, far) = on.view.floor(middle, frame.image, level) ?: return@mapNotNull null
        Sight(camera, at, far, box, "$camera#${frame.detector}#${box.track}").takeIf { at.x in 0.0..width && at.y in 0.0..height }
      }
    }
  }.sortedBy { it.far }

  val (named, unnamed) = seen.partition { it.box.identity?.name != null }
  val shown = named.groupBy { it.box.identity!!.name!! }.map { (name, sights) ->
    val weights = sights.map { 1 / (it.far * it.far) }
    fun mean(part: (Point) -> Double) = sights.indices.sumOf { part(sights[it].at) * weights[it] } / weights.sum()
    Whereabouts(name, Point(mean(Point::x), mean(Point::y)), sights.first().box) to sights.map { it.camera }
  }.toMutableList()
  unnamed.forEach { sight ->
    val known = shown.any { (other, on) -> sight.camera !in on && other.at.from(sight.at) < SAME * size }
    if (!known) shown += Whereabouts(sight.key, sight.at, sight.box) to listOf(sight.camera)
  }
  return shown.map { it.first }
}

/** Which way everybody faces, by where they went since they were last asked for. */
class Facings {
  private class Last(val at: Point, val facing: Double?)
  private val last = mutableMapOf<String, Last>()

  fun of(somebody: Whereabouts, size: Double): Whereabouts {
    val before = last.getOrPut(somebody.key) { Last(somebody.at, null) }
    if (somebody.at.from(before.at) < WENT * size) return somebody.copy(facing = before.facing)
    val angle = atan2(somebody.at.y - before.at.y, somebody.at.x - before.at.x)
    // The short way round from the one before.
    val rounds = before.facing?.let { round((it - angle) / (2 * PI)) } ?: 0.0
    val facing = angle + 2 * PI * rounds
    last[somebody.key] = Last(somebody.at, facing)
    return somebody.copy(facing = facing)
  }
}
