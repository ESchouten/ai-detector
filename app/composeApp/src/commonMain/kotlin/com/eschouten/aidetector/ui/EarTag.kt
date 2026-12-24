// Who somebody is, as it hangs in their ear: the same in a list, on a picture and on the floor plan.
package com.eschouten.aidetector.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.text.TextAutoSize
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathFillType
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.scale
import androidx.compose.ui.graphics.vector.PathParser
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.text
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/** A name beside the hole of an ear tag: on yellow, or on white while it is a guess. Its measures are
 *  in the [em] of its letters. */
class Tag(private val text: TextLayoutResult, private val sure: Boolean, private val em: Float) {
  val size = Size(text.size.width + 1.24f * em, 1.37f * em)

  fun DrawScope.draw(at: Offset) {
    val size = this@Tag.size
    val round = CornerRadius(0.26f * em)
    drawRoundRect(if (sure) Fixed.yellow else Color.White, at, size, round)
    if (!sure) {
      val edge = 0.09f * em
      drawRoundRect(Fixed.ink, at + Offset(edge / 2, edge / 2), Size(size.width - edge, size.height - edge), round, Stroke(edge))
    }
    val middle = at.y + size.height / 2
    drawCircle(Fixed.ink, 0.13f * em, Offset(at.x + 0.45f * em, middle))
    // Numbers have no part below their line, so they stand in the middle by their own height.
    drawText(text, Fixed.ink, Offset(at.x + 0.84f * em, middle + 0.35f * em - text.firstBaseline))
  }
}

/** Makes the tags of one size. */
class Tags(private val measurer: TextMeasurer, private val font: TextStyle, private val size: TextUnit, private val density: Density) {
  fun of(name: String, sure: Boolean) =
    Tag(measurer.measure(name, font.copy(fontSize = size, lineHeight = TextUnit.Unspecified), maxLines = 1), sure, with(density) { size.toPx() })
}

@Composable
fun rememberTags(size: TextUnit): Tags {
  val measurer = rememberTextMeasurer(cacheSize = 64)
  val (font, density) = MaterialTheme.typography.titleLarge to LocalDensity.current
  return remember(measurer, font, size, density) { Tags(measurer, font, size, density) }
}

@Composable
fun EarTag(name: String, size: TextUnit, modifier: Modifier = Modifier, sure: Boolean = true, onClick: (() -> Unit)? = null) {
  val tags = rememberTags(size)
  val said = if (sure) name else "$name?"
  val tag = remember(tags, said) { tags.of(said, sure) }
  val wide = with(LocalDensity.current) { tag.size.width.toDp() to tag.size.height.toDp() }
  val tapped = if (onClick == null) Modifier else Modifier.minimumInteractiveComponentSize().clickable(role = Role.Button, onClick = onClick)
  Canvas(modifier.then(tapped).size(wide.first, wide.second).semantics { text = AnnotatedString(said) }) { with(tag) { draw(Offset.Zero) } }
}

/** The outline of a whole tag, 160 wide and 150 high, with the hole that it hangs by. */
private const val WHOLE =
  "M62 4h36a10 10 0 0 1 10 10v14c0 6 3 9 8 10l24 5a16 16 0 0 1 13 16v68a16 16 0 0 1-16 16H23a16 16 0 0 1-16-16V59a16 16 0 0 1 13-16l24-5" +
    "c5-1 8-4 8-10V14A10 10 0 0 1 62 4zm18 10a8 8 0 1 0 0 16 8 8 0 0 0 0-16z"

/** A whole tag, for the page of the one who wears it. */
@Composable
fun WholeTag(name: String, modifier: Modifier = Modifier, width: Dp = 138.dp) = Box(modifier.width(width).aspectRatio(160f / 150)) {
  val whole = remember { PathParser().parsePathString(WHOLE).toPath().apply { fillType = PathFillType.EvenOdd } }
  Canvas(Modifier.fillMaxSize()) { scale(size.width / 160, Offset.Zero) { drawPath(whole, Fixed.yellow) } }
  Text(
    name, Modifier.fillMaxSize().padding(start = 14.dp, end = 14.dp, top = width * 0.34f, bottom = width * 0.1f),
    color = Fixed.ink, textAlign = TextAlign.Center, maxLines = 1,
    autoSize = TextAutoSize.StepBased(16.sp, 68.sp, 2.sp), style = MaterialTheme.typography.displayLarge.copy(fontWeight = FontWeight.ExtraBold),
  )
}
