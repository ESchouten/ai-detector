// A camera as it is now, with what the detectors find drawn on it as they draw it on the pictures
// they send (adapters/media/annotation.py): a box around a thing, and the tag of who is followed.
package com.eschouten.aidetector.ui

import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.animateRectAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.BoxWithConstraints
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
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.geometry.center
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.eschouten.aidetector.api.Camera
import com.eschouten.aidetector.api.LiveBox
import com.eschouten.aidetector.api.LiveFrame
import com.eschouten.aidetector.api.LiveIdentity
import com.eschouten.aidetector.api.LiveImage
import com.eschouten.aidetector.api.Snapshot
import com.eschouten.aidetector.texts.capital
import com.eschouten.aidetector.texts.percent
import com.eschouten.aidetector.texts.t
import kotlin.math.roundToInt

/** The middle of what a camera shows, or [whole] in the shape of its picture. [onSeen] is told of
 *  somebody who is tapped; without it a tap is for what the picture lies on. Around the [chosen]
 *  sightings is a line, and where they are looked for they are there [alone]. Without [marks] it is only
 *  a picture. */
@Composable
fun LivePicture(
  camera: Camera,
  modifier: Modifier = Modifier,
  whole: Boolean = false,
  marks: Boolean = true,
  chosen: Set<String> = emptySet(),
  alone: Boolean = false,
  follow: Pair<LiveImage, LiveBox>? = null,
  onSeen: ((LiveIdentity) -> Unit)? = null,
  over: @Composable BoxScope.() -> Unit = {},
) {
  val live = LocalSession.current.live
  live.Look(camera.id, frames = marks && camera.detectors.isNotEmpty())
  val picture = live.picture(camera.id)
  val image = picture?.image
  val shape = if (!whole) Modifier else Modifier.aspectRatio(if (image == null) 16f / 9 else image.width.toFloat() / image.height)
  BoxWithConstraints(modifier.then(shape).background(Fixed.empty), Alignment.Center) {
    if (image != null) {
      val view = Size(constraints.maxWidth.toFloat(), constraints.maxHeight.toFloat())
      val size = Size(image.width.toFloat(), image.height.toFloat())
      val middle = middle(size, view)
      // On the way to them, as a camera that turns.
      val part = animateRectAsState(follow?.let { (seen, box) -> around(box, seen, size, view) } ?: middle, tween(900, easing = LinearEasing))
      val said = t("{camera} live", "camera" to camera.name)
      Canvas(Modifier.fillMaxSize().semantics { contentDescription = said }) {
        fun Offset.pixels() = IntOffset((x * image.width).roundToInt(), (y * image.height).roundToInt())
        val (from, to) = part.value.run { topLeft.pixels() to bottomRight.pixels() }
        drawImage(
          image, from, IntSize(maxOf(1, to.x - from.x), maxOf(1, to.y - from.y)), dstSize = IntSize(this.size.width.roundToInt(), this.size.height.roundToInt()),
          filterQuality = FilterQuality.Medium,
        )
      }
      if (marks) {
        val frames = live.frames(camera.id)
        Found(if (alone) frames.map { it.of(chosen) } else frames, view, middle, chosen, onSeen)
      }
    } else if (picture == null) {
      CircularProgressIndicator(Modifier.size(24.dp), Fixed.quiet, strokeWidth = 2.dp)
    } else {
      Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(Space.s)) {
        Icon(Icons.Offline, null, tint = Fixed.quiet)
        Text(t("No picture"), color = Fixed.quiet, style = MaterialTheme.typography.bodySmall)
      }
    }
    over()
  }
}

// ---- the part of a picture that shows, in fractions of it -------------------------------

/** As much of the middle as fills the view. */
private fun middle(image: Size, view: Size): Rect {
  val wide = (view.width / view.height) / (image.width / image.height)
  val part = if (wide < 1) Size(wide, 1f) else Size(1f, 1 / wide)
  return Rect(Offset((1 - part.width) / 2, (1 - part.height) / 2), part)
}

/** Somebody with some room around them, and never so little of the picture that it is a blur. */
private fun around(box: LiveBox, seen: LiveImage, image: Size, view: Size): Rect {
  val largest = middle(image, view)
  val (wide, high) = (box.x2 - box.x1).toFloat() / seen.width to (box.y2 - box.y1).toFloat() / seen.height
  val scale = (1.35f * maxOf(wide / largest.width, high / largest.height)).coerceIn(0.4f, 1f)
  val part = Size(largest.width * scale, largest.height * scale)
  val at = Offset((box.x1 + box.x2) / 2f / seen.width, (box.y1 + box.y2) / 2f / seen.height) - part.center
  return Rect(Offset(at.x.coerceIn(0f, 1 - part.width), at.y.coerceIn(0f, 1 - part.height)), part)
}

// ---- what is found ----------------------------------------------------------------------

/** Without anybody who is followed but these. */
private fun LiveFrame.of(sightings: Set<String>) = copy(boxes = boxes.filter { !it.followed || it.identity?.sighting in sightings })

/** Who that is, or what: as a person calls what its detector looks for. */
private fun Snapshot.words(box: LiveBox, by: String): String? = box.identity?.label ?: box.label?.let { label ->
  val name = detector(by)?.classes?.find { it.id == label }?.name ?: capital(label.replace('_', ' '))
  listOfNotNull(name, box.confidence?.let(::percent)).joinToString(" ")
}

@Composable
private fun Found(frames: List<LiveFrame>, view: Size, part: Rect, chosen: Set<String>, onSeen: ((LiveIdentity) -> Unit)?) {
  val density = LocalDensity.current
  val small = view.width < with(density) { 480.dp.toPx() }
  val tags = rememberTags(if (small) 18.sp else 24.sp)
  val chips = Chipped(rememberTextMeasurer(cacheSize = 64), MaterialTheme.typography.labelMedium.copy(fontSize = if (small) 12.sp else 14.sp), density, view)
  val snapshot = LocalSession.current.snapshot
  val places = frames.flatMap { frame -> frame.boxes.map { Placed(it, snapshot.words(it, frame.detector), frame.image, view, part) } }
  val boxes = places.filterNot { it.box.followed }.map(chips::of)
  // Whoever is nearest is lowest in the picture, and lies on top.
  val marks = places.filter { it.box.followed && it.middle.x in 0f..view.width && it.middle.y in 0f..view.height }.sortedBy { it.middle.y }
    .map { Mark(it.box.identity, it.dot, it.around, tags.of(it.box.identity), it.outline()) }
  val beside = remember { Beside() }
  val names = remember(marks.map { it.around to it.tag?.size }, view) { beside.of(marks, view, between = with(density) { 1.dp.toPx() }).map { it.name } }
  val shown = marks.zip(names) { mark, name -> mark.copy(name = name) }
  Marks({ shown }, places.mapNotNull { it.words }.joinToString(), chosen, onSeen, Modifier.fillMaxSize()) {
    Canvas(Modifier.fillMaxSize()) { boxes.forEach { draw(it) } }
  }
}

/** Something that was found, where it is on the screen. */
private class Placed(val box: LiveBox, val words: String?, private val image: LiveImage, private val view: Size, private val part: Rect) {
  private fun at(x: Double, y: Double) =
    Offset(((x / image.width - part.left) / part.width * view.width).toFloat(), ((y / image.height - part.top) / part.height * view.height).toFloat())

  val around = Rect(at(box.x1.toDouble(), box.y1.toDouble()), at(box.x2.toDouble(), box.y2.toDouble()))
  val middle = around.center
  /** On their back, where they are mostly themselves and the line to their name is short. */
  val dot = Offset(middle.x, around.top + 0.3f * around.height)

  fun outline() = Path().apply {
    if (box.outline.size > 2) {
      box.outline.map { at(it.x, it.y) }.forEachIndexed { index, (x, y) -> if (index == 0) moveTo(x, y) else lineTo(x, y) }
      close()
    } else {
      addRect(around)
    }
  }
}

private class Boxed(val around: Rect, val chip: Rect?, val text: TextLayoutResult?)

private class Chipped(private val measurer: TextMeasurer, private val font: TextStyle, density: Density, private val view: Size) : Density by density {
  /** What it is stands under its box, or above one at the bottom of the picture. */
  fun of(placed: Placed): Boxed {
    val around = placed.around
    val text = placed.words?.let { measurer.measure(it, font.copy(Color.White), maxLines = 1) } ?: return Boxed(around, null, null)
    val size = Size(text.size.width + 12.dp.toPx(), text.size.height + 4.dp.toPx())
    val above = around.bottom + size.height > view.height && around.top - size.height >= 0
    val left = (around.left - 2.5.dp.toPx()).coerceIn(0f, maxOf(0f, view.width - size.width))
    val top = if (above) around.top - size.height + 1.5.dp.toPx() else around.bottom - 1.5.dp.toPx()
    return Boxed(around, Rect(Offset(left, top), size), text)
  }
}

private fun DrawScope.draw(boxed: Boxed) {
  val (around, chip, text) = Triple(boxed.around, boxed.chip, boxed.text)
  fun around(color: Color, width: Float) = drawRect(color, around.topLeft, around.size, style = Stroke(width, join = StrokeJoin.Miter))
  around(Fixed.ink, 5.dp.toPx())
  if (chip != null && text != null) {
    drawRect(Fixed.box, chip.topLeft, chip.size)
    drawRect(Fixed.ink, chip.topLeft, chip.size, style = Stroke(1.dp.toPx()))
    drawText(text, topLeft = chip.center - text.size.let { Offset(it.width / 2f, it.height / 2f) })
  }
  around(Fixed.box, 3.dp.toPx())
}
