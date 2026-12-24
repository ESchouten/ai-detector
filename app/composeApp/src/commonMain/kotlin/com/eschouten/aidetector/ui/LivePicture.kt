// A camera as it is now, with what the detectors find drawn on it as they draw it on the pictures
// they send (adapters/media/annotation.py): a box around a thing, and a mark on who is followed.
package com.eschouten.aidetector.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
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
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.IntSize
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
  val font = markFont()
  val density = LocalDensity.current
  var size by remember { mutableStateOf(IntSize.Zero) }
  val (boxes, marks) = remember(frames, size, density, font) {
    val drawing = frames.map { Drawing(it.image, size.toSize(), density, measurer, font) to it.boxes }
    val boxes = drawing.flatMap { (at, boxes) -> boxes.filterNot(LiveBox::followed).map(at::boxed) }
    // Whoever is nearest is lowest in the picture, and lies on top.
    val marks = apart(drawing.flatMap { (at, boxes) -> boxes.filter(LiveBox::followed).map(at::mark) }.sortedBy { it.dot.y }, size.toSize())
    boxes to marks
  }
  val said = frames.flatMap { it.boxes }.mapNotNull(::words).joinToString()
  Marks({ marks }, said, large, chosen, onSeen, Modifier.fillMaxSize().onSizeChanged { size = it }) {
    Canvas(Modifier.fillMaxSize()) { boxes.forEach { draw(it) } }
  }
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

private class Boxed(val around: Rect, val chip: Rect?, val text: TextLayoutResult?)

/** Lays things out on a picture that is fitted in the middle of what is drawn on. */
private class Drawing(image: LiveImage, size: Size, density: Density, val measurer: TextMeasurer, val font: TextStyle) : Density by density {
  private val scale = min(size.width / image.width, size.height / image.height)
  private val picture = Size(image.width * scale, image.height * scale)
    .let { Rect(Offset((size.width - it.width) / 2, (size.height - it.height) / 2), it) }
  private val small = picture.width < 480.dp.toPx()
  private val marker = Marker(small, measurer, font, density)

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

  fun mark(box: LiveBox): Mark {
    val around = Path().apply {
      if (box.outline.size > 2) {
        box.outline.map { at(it.x.toInt(), it.y.toInt()) }.forEachIndexed { index, (x, y) -> if (index == 0) moveTo(x, y) else lineTo(x, y) }
        close()
      } else {
        addRect(around(box))
      }
    }
    return marker.beside(box.identity, around(box), around, picture)
  }
}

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
