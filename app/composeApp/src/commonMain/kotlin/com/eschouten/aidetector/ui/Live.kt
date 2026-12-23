package com.eschouten.aidetector.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material.icons.filled.VideoLibrary
import androidx.compose.material.icons.filled.VideocamOff
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.SuggestionChip
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.eschouten.aidetector.api.Camera
import com.eschouten.aidetector.api.LiveBox
import com.eschouten.aidetector.api.LiveFrame
import com.eschouten.aidetector.api.Naming
import com.eschouten.aidetector.api.maps
import com.eschouten.aidetector.api.name
import com.eschouten.aidetector.api.names

/** Every camera live, with what the detectors find in it. */
@Composable
fun LiveScreen() {
  val session = LocalSession.current
  val cameras by session.cameras.collectAsState()
  val navigator = LocalNavigator.current
  val settings by session.settings.collectAsState()
  val maps = rememberLoad(settings) { maps() }
  var naming by remember { mutableStateOf<LiveBox?>(null) }
  naming?.let { box -> NameDialog(box) { naming = null } }
  DisposableEffect(cameras) {
    val ids = cameras.map { it.id }
    session.watch("live", ids, ids)
    onDispose { session.unwatch("live") }
  }
  LazyVerticalGrid(
    GridCells.Adaptive(minSize = 340.dp),
    Modifier.fillMaxSize(),
    contentPadding = ListPadding,
    horizontalArrangement = Arrangement.spacedBy(12.dp),
    verticalArrangement = Arrangement.spacedBy(12.dp),
  ) {
    maps.value.orEmpty().forEach { map ->
      item(key = "map/${map.kind}/${map.picture}", span = { GridItemSpan(maxLineSpan) }) {
        BarnMap(map, tap = { naming = it })
      }
    }
    items(cameras, key = { it.id }) { camera ->
      CameraTile(camera) { navigator.open(Route.Camera(camera.id)) }
    }
  }
}

@Composable
private fun CameraTile(camera: Camera, open: () -> Unit) {
  val session = LocalSession.current
  val status by session.status.collectAsState()
  val (tone, state) = cameraState(status?.cameras?.find { it.id == camera.id })
  Card(Modifier.fillMaxWidth().clickable(onClick = open)) {
    LivePicture(camera.id, Modifier.fillMaxWidth())
    Row(Modifier.padding(12.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
      Box(Modifier.size(8.dp).clip(CircleShape).background(toneColor(tone)))
      Text(camera.name, style = MaterialTheme.typography.titleSmall, modifier = Modifier.weight(1f), maxLines = 1,
        overflow = TextOverflow.Ellipsis)
      Text(state, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
  }
}

/** A camera's newest picture with what was found in it drawn on; [tap] gets the box tapped. */
@Composable
fun LivePicture(camera: String, modifier: Modifier = Modifier, tap: ((LiveBox) -> Unit)? = null) {
  val session = LocalSession.current
  val pictures by session.pictures.collectAsState()
  val frames by session.frames.collectAsState()
  val picture = pictures[camera]
  val found = frames[camera].orEmpty().values.toList()
  val image = found.firstOrNull()?.image
  val ratio = image?.let { it.width.toFloat() / it.height } ?: (16f / 9f)
  Box(modifier.aspectRatio(ratio).clip(RoundedCornerShape(12.dp)).background(Color(0xFF101310))) {
    when {
      picture != null -> JpegImage(picture.jpeg, null, Modifier.fillMaxSize(), ContentScale.FillBounds)
      camera in pictures -> Column(Modifier.align(Alignment.Center), horizontalAlignment = Alignment.CenterHorizontally) {
        Icon(Icons.Default.VideocamOff, null, tint = Color.White.copy(alpha = 0.7f))
        Text(w("live.no_picture", "No picture"), color = Color.White.copy(alpha = 0.7f))
      }
      else -> {}
    }
    if (found.isNotEmpty()) Findings(found, Modifier.fillMaxSize(), tap)
  }
}

@Composable
private fun Findings(frames: List<LiveFrame>, modifier: Modifier, tap: ((LiveBox) -> Unit)?) {
  val measurer = rememberTextMeasurer()
  val image = frames.first().image
  val boxes = frames.flatMap { it.boxes }
  val guess = w("live.guess", "{name}?")
  val tapping = if (tap == null) modifier else modifier.pointerInput(boxes) {
    detectTapGestures { at ->
      val x = at.x / size.width * image.width
      val y = at.y / size.height * image.height
      boxes.filter { it.identity != null && contains(it, x, y) }
        .minByOrNull { (it.x2 - it.x1) * (it.y2 - it.y1) }?.let(tap)
    }
  }
  Canvas(tapping) {
    val sx = size.width / image.width
    val sy = size.height / image.height
    boxes.forEach { box ->
      val named = box.identity?.name
      val colour = when {
        box.identity == null -> Color(0xFFFFC107)
        named != null -> Color(0xFF66BB6A)
        else -> Color(0xFF42A5F5)
      }
      if (box.outline.size > 2) {
        val path = Path().apply {
          box.outline.forEachIndexed { i, (x, y) -> if (i == 0) moveTo(x * sx, y * sy) else lineTo(x * sx, y * sy) }
          close()
        }
        drawPath(path, colour.copy(alpha = 0.18f))
        drawPath(path, colour, style = Stroke(2.dp.toPx()))
      } else {
        drawRect(colour, Offset(box.x1 * sx, box.y1 * sy), Size((box.x2 - box.x1) * sx, (box.y2 - box.y1) * sy),
          style = Stroke(2.dp.toPx()))
      }
      val label = named ?: box.identity?.candidates?.firstOrNull()?.let { guess.replace("{name}", it.name) } ?: box.label
      if (label != null) {
        val text = measurer.measure(label, TextStyle(color = Color.Black, fontSize = 12.sp, fontWeight = FontWeight.SemiBold))
        val at = Offset(box.x1 * sx, (box.y1 * sy - text.size.height - 4).coerceAtLeast(0f))
        drawRect(colour, at, Size(text.size.width + 8f, text.size.height + 4f))
        drawText(text, topLeft = at + Offset(4f, 2f))
      }
    }
  }
}

private fun contains(box: LiveBox, x: Float, y: Float): Boolean {
  if (box.outline.size > 2) {
    var inside = false
    var j = box.outline.lastIndex
    for (i in box.outline.indices) {
      val (xi, yi) = box.outline[i]
      val (xj, yj) = box.outline[j]
      if ((yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi).toFloat() + xi) inside = !inside
      j = i
    }
    return inside
  }
  return x in box.x1.toFloat()..box.x2.toFloat() && y in box.y1.toFloat()..box.y2.toFloat()
}

/** One camera large: tap an individual to name it. */
@Composable
fun CameraScreen(id: String, back: () -> Unit) {
  val session = LocalSession.current
  val cameras by session.cameras.collectAsState()
  val status by session.status.collectAsState()
  val navigator = LocalNavigator.current
  val camera = cameras.find { it.id == id }
  var naming by remember { mutableStateOf<LiveBox?>(null) }
  DisposableEffect(id) {
    session.watch("camera", listOf(id), listOf(id))
    onDispose { session.unwatch("camera") }
  }
  Page(camera?.name ?: "", back, actions = {
    IconButton(onClick = { navigator.goOpen(Part.Recordings, Route.Recordings) }) {
      Icon(Icons.Default.VideoLibrary, w("camera.recordings", "Recordings"))
    }
    IconButton(onClick = { navigator.goOpen(Part.Settings, Route.CameraEdit(id)) }) {
      Icon(Icons.Default.Edit, w("camera.edit", "Change camera"))
    }
  }) {
    LivePicture(id, Modifier.fillMaxWidth(), tap = { naming = it })
    val (tone, state) = cameraState(status?.cameras?.find { it.id == id })
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
      Box(Modifier.size(10.dp).clip(CircleShape).background(toneColor(tone)))
      Text(state)
    }
    val frames by session.frames.collectAsState()
    if (frames[id].orEmpty().values.any { frame -> frame.boxes.any { it.identity != null } }) {
      Note(w("camera.tap_hint", "Tap an outlined individual to name it."))
    }
  }
  naming?.let { box -> NameDialog(box) { naming = null } }
}

/** Gives the individual in a box a name: a guess to confirm, or one typed or picked. */
@Composable
fun NameDialog(box: LiveBox, close: () -> Unit) {
  val identity = box.identity ?: return
  val attempt = rememberAttempt()
  val known = rememberLoad(identity.kind) { names(identity.kind) }
  var typed by remember { mutableStateOf(identity.name.orEmpty()) }
  val session = LocalSession.current
  fun give(name: String, confirmed: Boolean) = attempt.run(false) {
    session.api.name(identity.kind, Naming(listOf(identity.sighting), name, confirmed))
    close()
  }
  AlertDialog(
    onDismissRequest = close,
    title = { Text(identity.name?.let { w("name.rename", "This is {name}", "name" to it) } ?: w("name.title", "Who is this?")) },
    text = {
      Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        val best = identity.candidates.firstOrNull()
        if (identity.name == null && best != null) {
          Text(w("name.guess", "It looks like {name}. Is that right?", "name" to best.name))
          Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(onClick = { give(best.name, true) }, enabled = !attempt.busy) { Text(w("name.yes", "Yes, {name}", "name" to best.name)) }
          }
        }
        OutlinedTextField(typed, { typed = it }, label = { Text(w("name.field", "Name or number")) }, singleLine = true)
        val suggestions = (identity.candidates.map { it.name } + known.value.orEmpty())
          .distinct().filter { typed.isBlank() || it.contains(typed, ignoreCase = true) }.take(8)
        if (suggestions.isNotEmpty()) Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
          suggestions.take(4).forEach { SuggestionChip(onClick = { typed = it }, label = { Text(it) }) }
        }
        ProblemNote(attempt.problem)
      }
    },
    confirmButton = { Button(onClick = { give(typed.trim(), false) }, enabled = typed.isNotBlank() && !attempt.busy) { Text(w("name.save", "Name")) } },
    dismissButton = { TextButton(onClick = close) { Text(w("common.cancel", "Cancel")) } },
  )
}
