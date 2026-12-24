// A camera as it is now, with what the detectors find drawn on it as they draw it on the pictures
// they send (adapters/media/annotation.py): a box around a thing, and for somebody who is followed
// a dot on them and a line to their name.
package com.eschouten.aidetector.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.waitForUpOrCancellation
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.size
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.RoundRect
import androidx.compose.ui.geometry.Size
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
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.unit.toSize
import com.eschouten.aidetector.api.Camera
import com.eschouten.aidetector.api.LiveBox
import com.eschouten.aidetector.api.LiveFrame
import com.eschouten.aidetector.api.LiveIdentity
import com.eschouten.aidetector.api.LiveImage
import com.eschouten.aidetector.texts.percent
import com.eschouten.aidetector.texts.t
import kotlin.math.min

/** [onSeen] is told of somebody who is tapped: on their name, and when it is [large] anywhere on them.
 *  Around the [chosen] sightings is a line, and where they are looked for they are there [alone]. */
@Composable
fun LivePicture(
  camera: Camera,
  modifier: Modifier = Modifier,
  large: Boolean = false,
  chosen: Set<String> = emptySet(),
  alone: Boolean = false,
  onSeen: (LiveIdentity) -> Unit = {},
  over: @Composable BoxScope.() -> Unit = {},
) {
  val live = LocalSession.current.live
  live.Look(camera.id, frames = camera.detectors.isNotEmpty())
  val picture = live.picture(camera.id)
  val image = picture?.image
  val shape = if (large && image != null) image.width.toFloat() / image.height else 16f / 9
  Box(modifier.aspectRatio(shape).background(OnPicture.empty), Alignment.Center) {
    if (image != null) {
      Image(image, t("{camera} live", "camera" to camera.name), Modifier.fillMaxSize(), contentScale = ContentScale.Fit)
      val frames = live.frames(camera.id)
      Found(if (alone) frames.map { it.of(chosen) } else frames, large, chosen, onSeen)
    } else if (picture == null) {
      CircularProgressIndicator(Modifier.size(24.dp), OnPicture.quiet, strokeWidth = 2.dp)
    } else {
      Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(Space.s)) {
        Icon(Icons.Offline, null, tint = OnPicture.quiet)
        Text(t("No picture"), color = OnPicture.quiet, style = MaterialTheme.typography.bodySmall)
      }
    }
    over()
  }
}

/** Without anybody who is followed but these. */
private fun LiveFrame.of(sightings: Set<String>) = copy(boxes = boxes.filter { !it.followed || it.identity?.sighting in sightings })

private fun words(box: LiveBox): String? =
  box.identity?.label ?: box.label?.let { label -> listOfNotNull(label, box.confidence?.let(::percent)).joinToString(" ") }

@Composable
private fun Found(frames: List<LiveFrame>, large: Boolean, chosen: Set<String>, onSeen: (LiveIdentity) -> Unit) {
  val measurer = rememberTextMeasurer(cacheSize = 64)
  val font = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold, lineHeight = TextUnit.Unspecified)
  val density = LocalDensity.current
  var size by remember { mutableStateOf(IntSize.Zero) }
  val (boxes, marks) = remember(frames, size, density, font) {
    val drawing = frames.map { Drawing(it.image, size.toSize(), density, measurer, font) to it.boxes }
    val boxes = drawing.flatMap { (at, boxes) -> boxes.filterNot(LiveBox::followed).map(at::boxed) }
    // Whoever is nearest is lowest in the picture, and lies on top.
    val marks = apart(drawing.flatMap { (at, boxes) -> boxes.filter(LiveBox::followed).map(at::mark) }.sortedBy { it.dot.y }, size.toSize())
    boxes to marks
  }
  val now by rememberUpdatedState(marks)
  val tell by rememberUpdatedState(onSeen)
  var pointed by remember { mutableStateOf<String?>(null) }
  val said = frames.flatMap { it.boxes }.mapNotNull(::words).joinToString()

  val margin = with(density) { 8.dp.toPx() }
  fun somebody(at: Offset): LiveIdentity? =
    (now.lastOrNull { at in it.reach(margin) } ?: now.takeIf { large }?.lastOrNull { at in it.body })?.identity

  Canvas(
    Modifier.fillMaxSize()
      .onSizeChanged { size = it }
      .semantics { contentDescription = said }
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
    boxes.forEach { draw(it) }
    if (large) marks.forEach { if (it.identity != null && (it.identity.sighting in chosen || it.identity.sighting == pointed)) drawAround(it) }
    marks.forEach { drawDot(it) }
    marks.forEach { drawName(it) }
  }
}

// ---- where everything comes -------------------------------------------------------------

private class Boxed(val around: Rect, val chip: Rect?, val text: TextLayoutResult?)

private data class Mark(
  val identity: LiveIdentity?,
  val dot: Offset,
  val radius: Float,
  val pill: Rect?,
  val text: TextLayoutResult?,
  /** The tick or the question mark at the end of the pill. */
  val question: TextLayoutResult?,
  val around: Path,
) {
  val body = PathHitTester(around)

  /** Where a finger finds the name. */
  fun reach(margin: Float) = (pill ?: Rect(dot, 0f)).inflate(margin)
}

/** Moves names up or down that would cover one of somebody nearer. */
private fun apart(marks: List<Mark>, size: Size): List<Mark> {
  val placed = mutableListOf<Rect>()
  return marks.asReversed().map { mark ->
    val pill = mark.pill ?: return@map mark
    val free = STEPS.map { pill.translate(0f, it * pill.height * 1.1f) }
      .firstOrNull { place -> place.top >= 0 && place.bottom <= size.height && placed.none(place::overlaps) } ?: pill
    placed += free
    mark.copy(pill = free)
  }.asReversed()
}

private val STEPS = listOf(0, -1, 1, -2, 2, -3, 3)

/** Lays things out on a picture that is fitted in the middle of what is drawn on. */
private class Drawing(image: LiveImage, size: Size, density: Density, val measurer: TextMeasurer, val font: TextStyle) : Density by density {
  private val scale = min(size.width / image.width, size.height / image.height)
  private val picture = Size(image.width * scale, image.height * scale)
    .let { Rect(Offset((size.width - it.width) / 2, (size.height - it.height) / 2), it) }
  private val small = picture.width < 480.dp.toPx()

  private fun at(x: Int, y: Int) = picture.topLeft + Offset(x * scale, y * scale)
  private fun around(box: LiveBox) = Rect(at(box.x1, box.y1), at(box.x2, box.y2))

  /** What it is stands under its box, or above one at the bottom of the picture. */
  fun boxed(box: LiveBox): Boxed {
    val around = around(box)
    val text = words(box)?.let { measurer.measure(it, font.copy(Color.White, if (small) 10.sp else 13.sp), maxLines = 1) }
      ?: return Boxed(around, null, null)
    val size = Size(text.size.width + 12.dp.toPx(), if (small) 18.dp.toPx() else 25.dp.toPx())
    val above = around.bottom + size.height > picture.bottom && around.top - size.height >= picture.top
    val left = (around.left - 2.5.dp.toPx()).coerceIn(picture.left, maxOf(picture.left, picture.right - size.width))
    val top = if (above) around.top - size.height + 1.5.dp.toPx() else around.bottom - 1.5.dp.toPx()
    return Boxed(around, Rect(Offset(left, top), size), text)
  }

  /** The name stands on the left, unless only the right has room for it. */
  fun mark(box: LiveBox): Mark {
    val around = around(box)
    val high = if (small) 20.dp.toPx() else 28.dp.toPx()
    val y = around.center.y.coerceIn(picture.top + high / 2, maxOf(picture.top + high / 2, picture.bottom - high / 2))
    val dot = Offset(around.center.x, y)
    val names = box.identity?.names.orEmpty()
    val text = if (names.isEmpty()) null
    else measurer.measure(names.joinToString(" / "), font.copy(NAME, if (small) 11.sp else 14.sp), maxLines = 1)
    val pill = text?.let {
      val wide = it.size.width + high * 1.7f
      val left = around.left - wide >= picture.left || around.right + wide > picture.right
      Rect(Offset(if (left) maxOf(picture.left, around.left - wide) else around.right, y - high / 2), Size(wide, high))
    }
    return Mark(
      box.identity, dot, if (small) 4.dp.toPx() else 5.dp.toPx(), pill, text,
      question = if (text == null || box.identity?.name != null) null else measurer.measure("?", font.copy(OnPicture.ink, if (small) 12.sp else 16.sp)),
      around = Path().apply {
        if (box.outline.size > 2) {
          box.outline.map { at(it.x.toInt(), it.y.toInt()) }.forEachIndexed { index, (x, y) -> if (index == 0) moveTo(x, y) else lineTo(x, y) }
          close()
        } else {
          addRect(around)
        }
      },
    )
  }
}

// ---- how it looks -----------------------------------------------------------------------

private val NAME = Color(0xFF262626)

private fun DrawScope.draw(boxed: Boxed) {
  val (around, chip, text) = Triple(boxed.around, boxed.chip, boxed.text)
  fun around(color: Color, width: Float) = drawRect(color, around.topLeft, around.size, style = Stroke(width, join = StrokeJoin.Miter))
  around(OnPicture.ink, 5.dp.toPx())
  if (chip != null && text != null) {
    drawRect(OnPicture.box, chip.topLeft, chip.size)
    drawRect(OnPicture.ink, chip.topLeft, chip.size, style = Stroke(1.dp.toPx()))
    drawText(text, topLeft = chip.center - text.size.let { Offset(it.width / 2f, it.height / 2f) })
  }
  around(OnPicture.box, 3.dp.toPx())
}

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
