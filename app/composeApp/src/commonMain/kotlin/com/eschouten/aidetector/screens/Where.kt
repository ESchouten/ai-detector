// On which cameras something is looked for, and where in their pictures.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.drag
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.ClipOp
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipPath
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.toSize
import com.eschouten.aidetector.api.Camera
import com.eschouten.aidetector.api.Point
import com.eschouten.aidetector.api.Watched
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.Buttons
import com.eschouten.aidetector.ui.CheckLine
import com.eschouten.aidetector.ui.Fixed
import com.eschouten.aidetector.ui.Group
import com.eschouten.aidetector.ui.IconAction
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.LivePicture
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.MainButton
import com.eschouten.aidetector.ui.Over
import com.eschouten.aidetector.ui.QuietButton
import kotlin.math.hypot

/** The cameras to look at, and of each the part of its picture that counts. */
@Composable
fun CameraChoice(about: String?, watched: Map<String, Watched>, onChange: (Map<String, Watched>) -> Unit) {
  val cameras = LocalSession.current.snapshot.cameras
  var drawing by remember { mutableStateOf<Camera?>(null) }
  val more = cameras.filterNot { it.id in watched }
  Group(t("Cameras"), about, action = {
    if (cameras.size > 2 && more.isNotEmpty()) QuietButton(t("All"), { onChange(watched + more.associate { it.id to Watched() }) })
  }) {
    cameras.forEach { camera ->
      val its = watched[camera.id]
      CheckLine(
        camera.name,
        its != null,
        { on -> onChange(if (on) watched + (camera.id to Watched()) else watched - camera.id) },
        detail = if (its == null) null else if (its.area == null) t("The whole picture") else t("A part of the picture"),
      ) {
        if (its != null) IconAction(Icons.Area, t("Choose a part of the picture"), { drawing = camera })
      }
    }
  }
  drawing?.let { camera ->
    AreaSheet(camera, watched[camera.id]?.area, { drawing = null }) { area -> onChange(watched + (camera.id to Watched(area))) }
  }
}

@Composable
private fun AreaSheet(camera: Camera, area: List<Point>?, onClose: () -> Unit, onArea: (List<Point>?) -> Unit) {
  var corners by remember { mutableStateOf(area.orEmpty()) }
  val before = remember { mutableStateListOf<List<Point>>() }
  Over(
    camera.name, onClose, width = 900.dp,
    detail = t("Tap the corners of the part that counts, and drag a corner to move it. A detection counts when its middle is inside."),
  ) {
    LivePicture(camera, Modifier.fillMaxWidth().clip(MaterialTheme.shapes.medium), whole = true, marks = false) {
      Corners(corners, onHold = { before += corners }) { corners = it }
    }
    Buttons {
      MainButton(
        if (corners.isEmpty()) t("Use the whole picture") else t("Use this part"),
        {
          onArea(corners.ifEmpty { null })
          onClose()
        },
        enabled = corners.isEmpty() || corners.size > 2,
      )
      QuietButton(t("Undo"), { corners = before.removeAt(before.lastIndex) }, icon = Icons.Undo, enabled = before.isNotEmpty())
      QuietButton(t("Start again"), {
        before += corners
        corners = emptyList()
      }, enabled = corners.isNotEmpty())
    }
  }
}

private fun Offset.within(size: IntSize) =
  Point((x / size.width).coerceIn(0f, 1f).toDouble(), (y / size.height).coerceIn(0f, 1f).toDouble())

private fun Point.on(size: Size) = Offset((x * size.width).toFloat(), (y * size.height).toFloat())

/** Which corner a new one comes after: on the side of the area that it is nearest to, so that the
 *  sides do not cross. */
internal fun sideOf(corners: List<Point>, at: Point): Int = if (corners.size < 3) corners.lastIndex
else corners.indices.minBy { index ->
  val (from, to) = corners[index] to corners[(index + 1) % corners.size]
  val (dx, dy) = to.x - from.x to to.y - from.y
  val along = (((at.x - from.x) * dx + (at.y - from.y) * dy) / (dx * dx + dy * dy)).takeIf(Double::isFinite) ?: 0.0
  val nearest = along.coerceIn(0.0, 1.0)
  hypot(at.x - from.x - nearest * dx, at.y - from.y - nearest * dy)
}

/** An area on a picture. A finger takes the corner that is under it, or makes one there. */
@Composable
private fun Corners(corners: List<Point>, onHold: () -> Unit, onChange: (List<Point>) -> Unit) {
  val now by rememberUpdatedState(corners)
  val hold by rememberUpdatedState(onHold)
  val change by rememberUpdatedState(onChange)
  Canvas(
    Modifier.fillMaxSize().pointerInput(Unit) {
      awaitEachGesture {
        val down = awaitFirstDown()
        val picture = size
        down.consume()
        hold()
        // What is on the screen follows a moment later than the finger.
        var area = now
        fun show(corners: List<Point>) {
          area = corners
          change(corners)
        }
        fun far(index: Int) = (area[index].on(picture.toSize()) - down.position).getDistance()
        var held = area.indices.minByOrNull(::far)?.takeIf { far(it) < 24.dp.toPx() } ?: -1
        if (held < 0) {
          val corner = down.position.within(picture)
          held = sideOf(area, corner) + 1
          show(area.toMutableList().apply { add(held, corner) })
        }
        drag(down.id) { finger ->
          finger.consume()
          show(area.toMutableList().apply { set(held, finger.position.within(picture)) })
        }
      }
    },
  ) {
    val around = Path()
    corners.map { it.on(size) }.forEachIndexed { index, (x, y) -> if (index == 0) around.moveTo(x, y) else around.lineTo(x, y) }
    around.close()
    if (corners.size > 2) clipPath(around, ClipOp.Difference) { drawRect(Color.Black.copy(alpha = 0.55f)) }
    drawPath(around, Color.White, style = Stroke(2.dp.toPx(), join = StrokeJoin.Round))
    corners.forEach { drawHandle(it.on(size)) }
  }
}

private fun DrawScope.drawHandle(at: Offset) {
  drawCircle(Fixed.ink, 10.dp.toPx(), at)
  drawCircle(Color.White, 8.5.dp.toPx(), at)
  drawCircle(Fixed.yellow, 5.dp.toPx(), at)
}

/** One place in a picture, which a tap puts somewhere else. */
@Composable
fun PlaceOnPicture(at: Point?, onPlace: (Point) -> Unit) {
  val place by rememberUpdatedState(onPlace)
  Canvas(
    Modifier.fillMaxSize().pointerInput(Unit) {
      awaitEachGesture {
        val down = awaitFirstDown()
        down.consume()
        place(down.position.within(size))
      }
    },
  ) { if (at != null) drawHandle(at.on(size)) }
}
