// Somebody who is followed, as the detector draws it on the pictures it sends
// (adapters/media/annotation.py): a dot on them and a line to their name.
package com.eschouten.aidetector.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.waitForUpOrCancellation
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.MaterialTheme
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
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipPath
import androidx.compose.ui.input.pointer.PointerEventType
import androidx.compose.ui.input.pointer.PointerIcon
import androidx.compose.ui.input.pointer.pointerHoverIcon
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.eschouten.aidetector.api.LiveIdentity

data class Mark(
  val identity: LiveIdentity?,
  val dot: Offset,
  val radius: Float,
  /** Where the name stands, for who has one or resembles somebody. */
  val pill: Rect?,
  val text: TextLayoutResult?,
  /** The question mark at the end of the pill, in place of a tick. */
  val question: TextLayoutResult?,
  val around: Path,
) {
  private val body by lazy { PathHitTester(around) }

  fun isAt(place: Offset) = place in body

  /** Where a finger finds the name. */
  fun reach(margin: Float) = (pill ?: Rect(dot, 0f)).inflate(margin)

  fun moved(by: Offset) = copy(dot = dot + by, pill = pill?.translate(by), around = Path().also { it.addPath(around, by) })
}

@Composable
fun markFont() = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold, lineHeight = TextUnit.Unspecified)

class Marker(private val small: Boolean, private val measurer: TextMeasurer, private val font: TextStyle, density: Density) : Density by density {
  private val high = if (small) 20.dp.toPx() else 28.dp.toPx()

  private fun mark(identity: LiveIdentity?, dot: Offset, around: Path, pill: (Size) -> Rect): Mark {
    val names = identity?.names.orEmpty()
    val text = if (names.isEmpty()) null
    else measurer.measure(names.joinToString(" / "), font.copy(NAME, if (small) 11.sp else 14.sp), maxLines = 1)
    val question = if (text == null || identity?.name != null) null else measurer.measure("?", font.copy(OnPicture.ink, if (small) 12.sp else 16.sp))
    return Mark(identity, dot, if (small) 4.dp.toPx() else 5.dp.toPx(), text?.let { pill(Size(it.size.width + high * 1.7f, high)) }, text, question, around)
  }

  /** With the name on the left of who fills [box] on a [picture], unless only the right has room for it. */
  fun beside(identity: LiveIdentity?, box: Rect, around: Path, picture: Rect): Mark {
    val y = box.center.y.coerceIn(picture.top + high / 2, maxOf(picture.top + high / 2, picture.bottom - high / 2))
    return mark(identity, Offset(box.center.x, y), around) { size ->
      val left = box.left - size.width >= picture.left || box.right + size.width > picture.right
      Rect(Offset(if (left) maxOf(picture.left, box.left - size.width) else box.right, y - high / 2), size)
    }
  }

  /** With the name on the place itself, in place of the dot. */
  fun on(identity: LiveIdentity?, place: Offset): Mark {
    val mark = mark(identity, place, Path()) { Rect(place - it.center, it) }
    val edge = (mark.pill ?: Rect(place, mark.radius)).inflate(3.dp.toPx())
    return mark.copy(around = Path().apply { addRoundRect(RoundRect(edge, CornerRadius(edge.height / 2))) })
  }
}

/** Shows [marks] on top of [content]. [onSeen] is told of who is tapped: on their name, and when it is
 *  [large] anywhere on them. Then there is also a line around the [chosen] sightings. */
@Composable
fun Marks(
  marks: () -> List<Mark>,
  said: String,
  large: Boolean,
  chosen: Set<String>,
  onSeen: (LiveIdentity) -> Unit,
  modifier: Modifier = Modifier,
  content: @Composable BoxScope.() -> Unit,
) {
  val now by rememberUpdatedState(marks)
  val tell by rememberUpdatedState(onSeen)
  var pointed by remember { mutableStateOf<String?>(null) }
  val margin = with(LocalDensity.current) { 8.dp.toPx() }
  fun somebody(at: Offset): LiveIdentity? = now().let { marks ->
    (marks.lastOrNull { at in it.reach(margin) } ?: marks.takeIf { large }?.lastOrNull { it.isAt(at) })?.identity
  }
  Box(
    modifier
      .semantics { contentDescription = said }
      .pointerHoverIcon(if (pointed == null) PointerIcon.Default else PointerIcon.Hand)
      .pointerInput(large) {
        awaitPointerEventScope {
          while (true) {
            val event = awaitPointerEvent()
            pointed = if (event.type == PointerEventType.Exit) null else somebody(event.changes.first().position)?.sighting
          }
        }
      }
      .pointerInput(large) {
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
      if (large) shown.forEach { if (it.identity != null && (it.identity.sighting in chosen || it.identity.sighting == pointed)) drawAround(it) }
      shown.forEach { drawDot(it) }
      shown.forEach { drawName(it) }
    }
  }
}

private val NAME = Color(0xFF262626)

private fun DrawScope.drawAround(mark: Mark) {
  drawPath(mark.around, Color.White.copy(alpha = 0.18f))
  drawPath(mark.around, OnPicture.ink, style = Stroke(6.dp.toPx(), join = StrokeJoin.Round))
  drawPath(mark.around, Color.White, style = Stroke(3.dp.toPx(), join = StrokeJoin.Round))
}

private val Mark.color get() = if (text == null) Color.White else if (question == null) OnPicture.sure else OnPicture.guess

/** On whom it is about, and the line from there to the name. */
private fun DrawScope.drawDot(mark: Mark) {
  val (pill, dot) = mark.pill to mark.dot
  if (pill != null) {
    val name = Offset(if (pill.center.x < dot.x) pill.right else pill.left, pill.center.y)
    if (dot !in pill) {
      drawLine(OnPicture.ink, name, dot, 5.dp.toPx())
      drawLine(Color.White, name, dot, 3.dp.toPx())
    }
  }
  drawCircle(OnPicture.ink, mark.radius + 3.dp.toPx(), dot)
  drawCircle(Color.White, mark.radius + 2.dp.toPx(), dot)
  drawCircle(mark.color, mark.radius, dot)
}

/** A white pill with a name, ending in a tick when it is sure and in a question mark when not. */
private fun DrawScope.drawName(mark: Mark) {
  val pill = mark.pill ?: return
  val name = mark.text ?: return
  val high = pill.height
  val round = CornerRadius(high / 2)
  drawRoundRect(Color.Black.copy(alpha = 0.35f), pill.topLeft + Offset(0f, 1.5.dp.toPx()), pill.size, round)
  drawRoundRect(Color.White, pill.topLeft, pill.size, round)
  clipPath(Path().apply { addRoundRect(RoundRect(pill, round)) }) {
    drawRect(mark.color, Offset(pill.right - high, pill.top), Size(high, high))
  }
  drawText(name, topLeft = Offset(pill.left + high * 0.36f, pill.center.y - name.size.height / 2f))
  val end = Offset(pill.right - high * 0.54f, pill.center.y)
  if (mark.question != null) {
    drawText(mark.question, topLeft = end - Offset(mark.question.size.width / 2f, mark.question.size.height / 2f))
  } else {
    val unit = high * 0.42f / 24
    val tick = Path().apply {
      moveTo(end.x + 8 * unit, end.y - 5.5f * unit)
      lineTo(end.x - 3 * unit, end.y + 5.5f * unit)
      lineTo(end.x - 8 * unit, end.y + 0.5f * unit)
    }
    drawPath(tick, Color.White, style = Stroke(3 * unit, cap = StrokeCap.Round, join = StrokeJoin.Round))
  }
}
