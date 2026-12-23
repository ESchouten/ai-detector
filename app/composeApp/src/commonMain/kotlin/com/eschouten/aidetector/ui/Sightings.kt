// Pictures that are kept of somebody.
package com.eschouten.aidetector.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.api.Point
import kotlin.math.min

/** A picture with a line around what it is about. The rest of it stays, so one sees where that was. */
@Composable
fun OutlinedPicture(url: String, outline: List<Point>, description: String?, modifier: Modifier = Modifier) {
  var size by remember(url) { mutableStateOf<Size?>(null) }
  Picture(url, description, modifier, ContentScale.Fit, onSize = { size = it }) {
    val image = size ?: return@Picture
    if (outline.size > 2) Canvas(Modifier.fillMaxSize()) {
      val scale = min(this.size.width / image.width, this.size.height / image.height)
      val left = (this.size.width - image.width * scale) / 2
      val top = (this.size.height - image.height * scale) / 2
      val around = Path().apply {
        outline.map { Offset(left + it.x.toFloat() * scale, top + it.y.toFloat() * scale) }
          .forEachIndexed { index, (x, y) -> if (index == 0) moveTo(x, y) else lineTo(x, y) }
        close()
      }
      drawPath(around, Color.Black.copy(alpha = 0.6f), style = Stroke(4.dp.toPx(), join = StrokeJoin.Round))
      drawPath(around, OnPicture.guess, style = Stroke(2.dp.toPx(), join = StrokeJoin.Round))
    }
  }
}
