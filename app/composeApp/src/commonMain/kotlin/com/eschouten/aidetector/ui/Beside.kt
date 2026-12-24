// Where a name lies beside the one it is of, so that one can still see who it is. The detector does the
// same on the pictures that it sends (adapters/media/annotation.py): change both together.
package com.eschouten.aidetector.ui

import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import kotlin.math.abs
import kotlin.math.min

/** Between somebody and their name, in the height of a name. */
private const val GAP = 0.25f

/** What counts against a side: covering another name as much as so many times covering somebody, a line
 *  of one name's height, and moving there from another side. */
private const val TAKEN = 3f
private const val FAR = 0.2f
private const val MOVED = 0.6f

/** Remembers on which side of each their name is, so that it does not jump from one to another. */
class Beside {
  private var sides = emptyMap<String?, Int>()

  /** Each of [marks] with its name on the side where that covers the least of anybody, and [between]
   *  itself and other names at least so much. */
  fun of(marks: List<Mark>, view: Size, between: Float): List<Mark> {
    val names = mutableMapOf<Mark, Rect>()
    val chosen = mutableMapOf<String?, Int>()
    // Who is nearest is lowest in the picture, and chooses first.
    marks.filter { it.tag != null }.sortedByDescending { it.around.bottom }.forEach { mark ->
      val before = sides[mark.identity?.sighting]
      val (side, name) = mark.sides(view).withIndex().minBy { (side, name) ->
        val covers = marks.map { name.shared(it.around) }.sum() + TAKEN * names.values.map(name::shared).sum()
        covers + FAR * (name.center - mark.at).getDistance() / name.height + if (before == null || before == side) 0f else MOVED
      }
      names[mark] = name
      chosen[mark.identity?.sighting] = side
    }
    sides = chosen
    val free = names.keys.zip(apart(names.values.map { it.inflate(between) }, view)).toMap()
    return marks.map { mark -> free[mark]?.let { mark.copy(name = it.center) } ?: mark }
  }
}

/** Above, right, left and below. */
private fun Mark.sides(view: Size): List<Rect> {
  val size = checkNotNull(tag).size
  val (across, along) = size.width / 2 to size.height / 2
  val gap = GAP * size.height
  return listOf(
    Offset(at.x, around.top - gap - along), Offset(around.right + gap + across, at.y), Offset(around.left - gap - across, at.y), Offset(at.x, around.bottom + gap + along),
  ).map { Rect(it - Offset(across, along), size).within(view) }
}

/** How much of this [other] shares, as a part of this. */
private fun Rect.shared(other: Rect): Float = intersect(other).let { if (it.isEmpty) 0f else it.width * it.height / (width * height) }

private fun Rect.within(view: Size) =
  Rect(Offset(left.coerceIn(0f, maxOf(0f, view.width - width)), top.coerceIn(0f, maxOf(0f, view.height - height))), size)

/** Rounds in which names that lie apart do so. A crowd without room for everybody stays as it is. */
private const val ROUNDS = 200

/** Names where they are, or as little beside that as keeps them within [size] and from covering another. */
fun apart(names: List<Rect>, size: Size): List<Rect> {
  val places = names.map { it.within(size) }.toMutableList()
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
      places[one] = to.translate(push / 2f).within(size)
      places[other] = from.translate(places[one].topLeft - to.topLeft - push).within(size)
      moved = true
    }
    if (!moved) return places
  }
  return places
}
