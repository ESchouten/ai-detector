// Who is where on a picture, as the detector draws it on the pictures that it sends
// (adapters/media/annotation.py): their ear tag, on them.
package com.eschouten.aidetector.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.waitForUpOrCancellation
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.RoundRect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.geometry.center
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathHitTester
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.PointerEventType
import androidx.compose.ui.input.pointer.PointerIcon
import androidx.compose.ui.input.pointer.pointerHoverIcon
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.CustomAccessibilityAction
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.customActions
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.api.LiveIdentity
import com.eschouten.aidetector.texts.t
import kotlin.math.abs
import kotlin.math.min

/** Somebody on a picture. Who resembles nobody has no [tag], and shows as a dot. Where one sees them
 *  large, there is an [outline] of them too. */
data class Mark(val identity: LiveIdentity?, val at: Offset, val tag: Tag?, val outline: Path? = null) {
  private val body by lazy { outline?.let(::PathHitTester) }
  val place get() = (tag?.size ?: Size.Zero).let { Rect(at - it.center, it) }

  fun isOn(spot: Offset) = body?.contains(spot) == true
}

fun Tags.of(identity: LiveIdentity?): Tag? = identity?.takeIf { it.names.isNotEmpty() }?.let { of(it.names.joinToString(" / "), sure = it.name != null) }

/** Shows [marks] on top of [content]. [onSeen] is told of who is tapped: on their tag, or anywhere in
 *  their outline. Around the [chosen] sightings is a line. */
@Composable
fun Marks(
  marks: () -> List<Mark>,
  said: String,
  chosen: Set<String>,
  onSeen: (LiveIdentity) -> Unit,
  modifier: Modifier = Modifier,
  content: @Composable BoxScope.() -> Unit,
) {
  val now by rememberUpdatedState(marks)
  val tell by rememberUpdatedState(onSeen)
  var pointed by remember { mutableStateOf<String?>(null) }
  val reach = with(LocalDensity.current) { 8.dp.toPx() }
  fun somebody(at: Offset): LiveIdentity? = now().let { marks ->
    (marks.lastOrNull { at in it.place.inflate(reach) } ?: marks.lastOrNull { it.isOn(at) })?.identity
  }
  Box(
    modifier
      .semantics {
        contentDescription = said
        customActions = now().mapNotNull { it.identity }.map { seen -> CustomAccessibilityAction(seen.label ?: t("Who is this?")) { tell(seen).let { true } } }
      }
      .pointerHoverIcon(if (pointed == null) PointerIcon.Default else PointerIcon.Hand)
      .pointerInput(Unit) {
        awaitPointerEventScope {
          while (true) {
            val event = awaitPointerEvent()
            pointed = if (event.type == PointerEventType.Exit) null else somebody(event.changes.first().position)?.sighting
          }
        }
      }
      .pointerInput(Unit) {
        // What is not a tap on somebody is for what this lies on.
        awaitEachGesture {
          val down = awaitFirstDown()
          val tapped = somebody(down.position) ?: return@awaitEachGesture
          down.consume()
          waitForUpOrCancellation()?.let {
            it.consume()
            tell(tapped)
          }
        }
      },
  ) {
    content()
    Canvas(Modifier.fillMaxSize()) {
      val shown = marks()
      shown.filter { it.identity != null && (it.identity.sighting in chosen || it.identity.sighting == pointed) }.forEach { drawAround(it) }
      shown.forEach { mark -> if (mark.tag == null) drawDot(mark.at) else with(mark.tag) { draw(mark.place.topLeft) } }
    }
  }
}

private fun DrawScope.drawAround(mark: Mark) {
  val around = mark.outline ?: Path().apply { addRoundRect(RoundRect(mark.place.inflate(3.dp.toPx()), CornerRadius(6.dp.toPx()))) }
  drawPath(around, Color.White.copy(alpha = 0.18f))
  drawPath(around, Fixed.ink, style = Stroke(6.dp.toPx(), join = StrokeJoin.Round))
  drawPath(around, Color.White, style = Stroke(3.dp.toPx(), join = StrokeJoin.Round))
}

private fun DrawScope.drawDot(at: Offset) {
  drawCircle(Fixed.ink, 7.dp.toPx(), at)
  drawCircle(Color.White, 5.5.dp.toPx(), at)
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

/** The marks with their tags [apart] from each other, a few pixels [between] them. */
fun apart(marks: List<Mark>, size: Size, between: Float): List<Mark> {
  val free = apart(marks.filter { it.tag != null }.map { it.place.inflate(between) }, size).iterator()
  return marks.map { if (it.tag == null) it else it.copy(at = free.next().center) }
}
