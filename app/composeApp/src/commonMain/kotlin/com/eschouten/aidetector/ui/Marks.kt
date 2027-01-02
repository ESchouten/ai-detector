// Who is where on a picture, as the detector draws it on the pictures that it sends
// (adapters/media/annotation.py): a dot on them, and a line from it to the tag with their name.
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

/** Somebody on a picture: the dot [at] them, what they take up [around] it, and the [tag] with the middle
 *  of it at [name]. Who resembles nobody has no tag. Where one sees them large, there is an [outline] of
 *  them too. */
data class Mark(val identity: LiveIdentity?, val at: Offset, val around: Rect, val tag: Tag?, val outline: Path? = null, val name: Offset = at) {
  private val body by lazy { outline?.let(::PathHitTester) }
  val place get() = (tag?.size ?: Size.Zero).let { Rect(name - it.center, it) }

  fun isOn(spot: Offset) = body?.contains(spot) == true
}

fun Tags.of(identity: LiveIdentity?): Tag? = identity?.takeIf { it.names.isNotEmpty() }?.let { of(it.names.joinToString(" / "), sure = it.name != null) }

/** Shows [marks] on top of [content]. [onSeen], if any, is told of who is tapped: on their tag or their
 *  dot, or anywhere in their outline. Around the [chosen] sightings is a line. */
@Composable
fun Marks(
  marks: () -> List<Mark>,
  said: String,
  chosen: Set<String>,
  onSeen: ((LiveIdentity) -> Unit)?,
  modifier: Modifier = Modifier,
  content: @Composable BoxScope.() -> Unit,
) {
  val now by rememberUpdatedState(marks)
  val tell by rememberUpdatedState(onSeen)
  var pointed by remember { mutableStateOf<String?>(null) }
  val reach = with(LocalDensity.current) { 8.dp.toPx() }
  fun somebody(at: Offset): LiveIdentity? = now().takeIf { tell != null }?.let { marks ->
    (marks.lastOrNull { at in it.place.inflate(reach) || (at - it.at).getDistance() < reach } ?: marks.lastOrNull { it.isOn(at) })?.identity
  }
  Box(
    modifier
      .semantics {
        contentDescription = said
        onSeen?.let { customActions = now().mapNotNull { it.identity }.map { seen -> CustomAccessibilityAction(seen.label ?: t("Who is this?")) { it(seen).let { true } } } }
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
            tell?.invoke(tapped)
          }
        }
      },
  ) {
    content()
    Canvas(Modifier.fillMaxSize()) {
      val shown = marks()
      shown.filter { it.identity != null && (it.identity.sighting in chosen || it.identity.sighting == pointed) }.forEach { drawAround(it) }
      shown.forEach { mark ->
        val color = mark.tag?.color ?: Color.White
        if (mark.tag != null) listOf(Fixed.ink to 5.dp, color to 2.dp).forEach { (color, width) -> drawLine(color, mark.at, mark.name, width.toPx()) }
        drawCircle(Fixed.ink, 6.5.dp.toPx(), mark.at)
        drawCircle(color, 4.5.dp.toPx(), mark.at)
      }
      shown.forEach { mark -> mark.tag?.run { draw(mark.place.topLeft) } }
    }
  }
}

private fun DrawScope.drawAround(mark: Mark) {
  val around = mark.outline ?: Path().apply { addRoundRect(RoundRect(mark.place.inflate(3.dp.toPx()), CornerRadius(6.dp.toPx()))) }
  drawPath(around, Color.White.copy(alpha = 0.18f))
  drawPath(around, Fixed.ink, style = Stroke(6.dp.toPx(), join = StrokeJoin.Round))
  drawPath(around, Color.White, style = Stroke(3.dp.toPx(), join = StrokeJoin.Round))
}
