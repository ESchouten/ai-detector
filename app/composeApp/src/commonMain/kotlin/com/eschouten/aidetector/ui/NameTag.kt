// Who somebody is, as a tag with their name: the same in a list, on a picture and on the floor plan.
package com.eschouten.aidetector.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.wrapContentHeight
import androidx.compose.foundation.text.TextAutoSize
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.minimumInteractiveComponentSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathFillType
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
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

/** A name on yellow, or on white while it is a guess. Where a camera says who somebody is, a check mark
 *  or, for a guess, a question mark stands behind it. Its measures are in the [em] of its letters. */
class Tag(private val text: TextLayoutResult, private val question: TextLayoutResult, private val sure: Boolean?, private val em: Float) {
  val size = Size(text.size.width + (if (sure == null) 0.8f else 1.49f) * em, 1.37f * em)
  val color = if (sure == false) Color.White else Fixed.yellow

  fun DrawScope.draw(at: Offset) {
    val size = this@Tag.size
    val round = CornerRadius(0.26f * em)
    drawRoundRect(color, at, size, round)
    if (sure == false) {
      val edge = 0.09f * em
      drawRoundRect(Fixed.ink, at + Offset(edge / 2, edge / 2), Size(size.width - edge, size.height - edge), round, Stroke(edge))
    }
    val middle = at.y + size.height / 2
    // Numbers have no part below their line, so they stand in the middle by their own height.
    drawText(text, Fixed.ink, Offset(at.x + 0.4f * em, middle + CAPITAL / 2 * em - text.firstBaseline))
    if (sure != null) mark(Offset(at.x + size.width - 0.6f * em, middle), sure)
  }

  private fun DrawScope.mark(at: Offset, sure: Boolean) {
    drawCircle(Fixed.ink, 0.39f * em, at)
    if (!sure) return drawText(question, Color.White, at + Offset(-question.size.width / 2f, CAPITAL / 2 * QUESTION * em - question.firstBaseline))
    val check = Path().apply {
      moveTo(at.x - 0.18f * em, at.y + 0.01f * em)
      lineTo(at.x - 0.05f * em, at.y + 0.14f * em)
      lineTo(at.x + 0.18f * em, at.y - 0.13f * em)
    }
    drawPath(check, Fixed.yellow, style = Stroke(0.11f * em, cap = StrokeCap.Round, join = StrokeJoin.Round))
  }
}

/** How high a number is and how large the question mark, as parts of the letters. */
private const val CAPITAL = 0.7f
private const val QUESTION = 0.72f

/** Makes the tags of one size. */
class Tags(private val measurer: TextMeasurer, private val font: TextStyle, private val size: TextUnit, private val density: Density) {
  private fun measured(text: String, size: TextUnit) = measurer.measure(text, font.copy(fontSize = size, lineHeight = TextUnit.Unspecified), maxLines = 1)

  fun of(name: String, sure: Boolean?) = Tag(measured(name, size), measured("?", size * QUESTION), sure, with(density) { size.toPx() })
}

@Composable
fun rememberTags(size: TextUnit): Tags {
  val measurer = rememberTextMeasurer(cacheSize = 64)
  val (font, density) = MaterialTheme.typography.titleLarge to LocalDensity.current
  return remember(measurer, font, size, density) { Tags(measurer, font, size, density) }
}

/** [sure] is what a camera makes of who this is; none where that is not what the tag tells. */
@Composable
fun NameTag(name: String, size: TextUnit, modifier: Modifier = Modifier, sure: Boolean? = null, onClick: (() -> Unit)? = null) {
  val tags = rememberTags(size)
  val tag = remember(tags, name, sure) { tags.of(name, sure) }
  val said = if (sure == false) "$name?" else name
  val wide = with(LocalDensity.current) { tag.size.width.toDp() to tag.size.height.toDp() }
  val tapped = if (onClick == null) Modifier else Modifier.minimumInteractiveComponentSize().clickable(role = Role.Button, onClick = onClick)
  Canvas(modifier.then(tapped).size(wide.first, wide.second).semantics { text = AnnotatedString(said) }) { with(tag) { draw(Offset.Zero) } }
}

/** The name of the one a page is about, on what those of their kind wear: [worn], as a path of 160 by 150,
 *  or a plain card. */
@Composable
fun WornTag(name: String, worn: String?, modifier: Modifier = Modifier, width: Dp = 138.dp) {
  val shape = remember(worn) { worn?.let { PathParser().parsePathString(it).toPath().apply { fillType = PathFillType.EvenOdd } } }
  val card = if (shape == null) Modifier.aspectRatio(160f / 96).background(Fixed.yellow, MaterialTheme.shapes.large)
  else Modifier.aspectRatio(160f / 150).drawBehind { scale(size.width / 160, Offset.Zero) { drawPath(shape, Fixed.yellow) } }
  Text(
    name, modifier.width(width).then(card).padding(horizontal = 14.dp).padding(top = if (shape == null) 14.dp else width * 0.34f, bottom = 14.dp).wrapContentHeight(),
    color = Fixed.ink, textAlign = TextAlign.Center, maxLines = 1,
    autoSize = TextAutoSize.StepBased(16.sp, 68.sp, 2.sp), style = MaterialTheme.typography.displayLarge.copy(fontWeight = FontWeight.ExtraBold),
  )
}
