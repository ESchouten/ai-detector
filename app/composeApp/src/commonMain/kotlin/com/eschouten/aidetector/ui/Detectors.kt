package com.eschouten.aidetector.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Checkbox
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.api.ApiJson
import com.eschouten.aidetector.api.Choice
import com.eschouten.aidetector.api.addDetector
import com.eschouten.aidetector.api.changeDetector
import com.eschouten.aidetector.api.connections
import com.eschouten.aidetector.api.detectorPreset
import com.eschouten.aidetector.api.detectorPresets
import com.eschouten.aidetector.api.detectors
import com.eschouten.aidetector.api.removeDetector
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive

// A detector stays the JSON object its settings are, so that what no page offers is kept as it is.

private fun JsonObject.text(key: String) = (this[key] as? JsonPrimitive)?.contentOrNull
private fun JsonObject.obj(key: String) = this[key] as? JsonObject
private fun JsonObject.with(key: String, value: JsonElement?) = JsonObject(if (value == null) this - key else this + (key to value))

val JsonObject.detectorName get() = text("name").orEmpty()
val JsonObject.presetId get() = obj("preset")?.text("id")
val JsonObject.presetMode get() = obj("preset")?.text("mode")
val JsonObject.cameraIds get() = obj("cameras")?.keys.orEmpty()

@Composable
fun DetectorsPage(back: () -> Unit) {
  val navigator = LocalNavigator.current
  val session = LocalSession.current
  val settings by session.settings.collectAsState()
  val cameras by session.cameras.collectAsState()
  val detectors = rememberLoad(settings) { detectors() }
  Page(w("detectors.title", "Detectors"), back, actions = {
    IconButton(onClick = { navigator.open(Route.DetectorEdit(null)) }) { Icon(Icons.Default.Add, w("detectors.add", "Add a detector")) }
  }) {
    Text(w("detectors.text", "A detector looks for one thing, such as a cow in heat, on the cameras you give it."),
      color = MaterialTheme.colorScheme.onSurfaceVariant)
    Loaded(detectors) { all ->
      all.forEach { detector ->
        val id = detector.text("id").orEmpty()
        val identity = (detector["identity"] as? JsonPrimitive)?.booleanOrNull == true
        Card(Modifier.fillMaxWidth().clickable(enabled = !identity) { navigator.open(Route.DetectorEdit(id)) }) {
          Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Text(detector.detectorName, style = MaterialTheme.typography.titleMedium)
            detector.presetId?.let { presetName(it + (detector.presetMode?.let { m -> ".$m" } ?: "")) }
              ?.takeIf { it != detector.detectorName }?.let { Text(it, color = MaterialTheme.colorScheme.onSurfaceVariant) }
            Text(detector.cameraIds.mapNotNull { c -> cameras.find { it.id == c }?.name }.joinToString(", ").ifEmpty { w("detectors.no_cameras", "No camera") },
              style = MaterialTheme.typography.bodySmall)
            if (identity) Text(w("detectors.identity", "Brought by recognising; change it there."), style = MaterialTheme.typography.bodySmall,
              color = MaterialTheme.colorScheme.onSurfaceVariant)
          }
        }
      }
    }
    Button(onClick = { navigator.open(Route.DetectorEdit(null)) }) { Text(w("detectors.add", "Add a detector")) }
  }
}

@Composable
fun DetectorEditPage(id: String?, back: () -> Unit) {
  val session = LocalSession.current
  val cameras by session.cameras.collectAsState()
  val presets = rememberLoad { detectorPresets() }
  val connections = rememberLoad { connections() }
  val loaded = rememberLoad(id) { id?.let { wanted -> detectors().find { it.text("id") == wanted } } }
  val attempt = rememberAttempt()
  var detector by remember { mutableStateOf<JsonObject?>(null) }
  var removing by remember { mutableStateOf(false) }
  var area by remember { mutableStateOf<String?>(null) }
  var raw by remember { mutableStateOf(false) }
  LaunchedEffect(loaded.value) { if (id != null) loaded.value?.let { detector = JsonObject(it - "id" - "identity") } }

  val names = presets.value.orEmpty().associate { it.id to presetName(it.id) }
  fun choose(choice: Choice, mode: String?) = attempt.run(false) {
    val made = session.api.detectorPreset(choice.id, mode)
    val before = detector
    detector = if (before == null) made.with("name", JsonPrimitive(names[choice.id] ?: choice.id))
    else made.with("name", before["name"]).with("cameras", before["cameras"]).with("exporters", before["exporters"] ?: made["exporters"])
  }

  Page(detector?.detectorName?.ifBlank { null } ?: w("detectors.add", "Add a detector"), back, actions = {
    if (id != null) IconButton(onClick = { removing = true }) { Icon(Icons.Default.Delete, w("detectors.remove", "Remove detector")) }
  }) {
    Section(w("detector.preset", "What it looks for")) {
      Loaded(presets) { all ->
        all.forEach { choice ->
          val chosen = detector?.presetId == choice.id
          Card(Modifier.fillMaxWidth().clickable { choose(choice, choice.modes.firstOrNull { it == detector?.presetMode }) },
            colors = CardDefaults.cardColors(containerColor = if (chosen) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.surface)) {
            Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
              Text(presetName(choice.id), style = MaterialTheme.typography.titleSmall)
              presetPurpose(choice.id)?.let { Text(it, style = MaterialTheme.typography.bodySmall) }
              if (chosen && choice.modes.isNotEmpty()) FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                FilterChip(detector?.presetMode == null, { choose(choice, null) }, label = { Text(w("mode.standard", "standard")) })
                choice.modes.forEach { mode -> FilterChip(detector?.presetMode == mode, { choose(choice, mode) }, label = { Text(modeName(mode)) }) }
              }
            }
          }
        }
      }
      detector?.obj("preset")?.let { preset ->
        SettingSwitch(w("detector.auto_update", "Follow new versions of the preset"), w("detector.auto_update_text", "Better settings arrive by themselves."),
          (preset["auto_update"] as? JsonPrimitive)?.booleanOrNull != false) { on ->
          detector = detector!!.with("preset", preset.with("auto_update", JsonPrimitive(on)))
        }
      }
    }
    val current = detector ?: run { ProblemNote(attempt.problem); return@Page }
    Section(w("detector.name", "Name")) {
      OutlinedTextField(current.detectorName, { detector = current.with("name", JsonPrimitive(it)) }, Modifier.fillMaxWidth(), singleLine = true)
    }
    Section(w("detector.cameras", "Cameras")) {
      val watched = current.obj("cameras") ?: JsonObject(emptyMap())
      cameras.forEach { camera ->
        val on = camera.id in watched
        Row(verticalAlignment = Alignment.CenterVertically) {
          Checkbox(on, { checked ->
            val changed = if (checked) watched + (camera.id to JsonObject(emptyMap())) else watched - camera.id
            detector = current.with("cameras", JsonObject(changed))
          })
          Text(camera.name, Modifier.weight(1f))
          if (on) TextButton(onClick = { area = camera.id }) {
            Text(if (watched[camera.id]?.jsonObject?.get("area").let { it != null && it != JsonNull }) w("detector.area_change", "Change area")
            else w("detector.area", "Only a part"))
          }
        }
      }
    }
    Section(w("detector.check", "AI check")) {
      val questions = (current["vlm"] as? JsonArray).orEmpty()
      if (questions.isEmpty()) Text(w("detector.no_check", "This detector asks no AI."), color = MaterialTheme.colorScheme.onSurfaceVariant)
      else {
        Text(w("detector.check_text", "Before an alert goes, an AI looks at the pictures again. Choose which one answers."),
          color = MaterialTheme.colorScheme.onSurfaceVariant)
        val first = questions.first().jsonObject
        FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
          FilterChip(first.text("connection") == null, { detector = current.with("vlm", JsonArray(listOf(JsonObject(first - "connection")) + questions.drop(1))) },
            label = { Text(w("detector.no_connection", "None, alert at once")) })
          connections.value.orEmpty().forEach { connection ->
            val cid = connection.text("id").orEmpty()
            FilterChip(first.text("connection") == cid, {
              detector = current.with("vlm", JsonArray(listOf(first.with("connection", JsonPrimitive(cid))) + questions.drop(1)))
            }, label = { Text(connection.text("name") ?: connection["model"]?.let { m -> (m as? JsonPrimitive)?.content ?: m.jsonArray.first().jsonPrimitive.content }.orEmpty()) })
          }
        }
      }
    }
    Section(w("detector.all", "All of its settings")) {
      if (raw) {
        var text by remember { mutableStateOf(pretty.encodeToString(JsonObject.serializer(), current)) }
        OutlinedTextField(text, { text = it }, Modifier.fillMaxWidth().heightIn(min = 240.dp),
          textStyle = MaterialTheme.typography.bodySmall.copy(fontFamily = FontFamily.Monospace))
        Button(onClick = { runCatching { ApiJson.parseToJsonElement(text).jsonObject }.getOrNull()?.let { detector = it; raw = false } }) {
          Text(w("detector.apply", "Use this"))
        }
      } else TextButton(onClick = { raw = true }) { Text(w("detector.show_all", "Show as text")) }
    }
    ProblemNote(attempt.problem)
    Button(onClick = {
      attempt.run {
        if (id == null) session.api.addDetector(current) else session.api.changeDetector(id, current)
        back()
      }
    }, enabled = !attempt.busy && current.detectorName.isNotBlank() && current.cameraIds.isNotEmpty()) { Text(w("common.save", "Save")) }
  }
  area?.let { camera ->
    val current = detector ?: return@let
    val watched = current.obj("cameras") ?: JsonObject(emptyMap())
    val points = watched[camera]?.jsonObject?.get("area")?.let { it as? JsonArray }?.map { p -> p.jsonArray.map { it.jsonPrimitive.doubleOrNull ?: 0.0 } }
    AreaDialog(camera, points.orEmpty(), { area = null }) { chosen ->
      val value: JsonElement = if (chosen.size < 3) JsonNull else buildJsonArray { chosen.forEach { (x, y) -> add(buildJsonArray { add(JsonPrimitive(x)); add(JsonPrimitive(y)) }) } }
      val changed = (watched[camera]?.jsonObject ?: JsonObject(emptyMap())).let { if (value == JsonNull) it - "area" else it + ("area" to value) }
      detector = current.with("cameras", JsonObject(watched + (camera to JsonObject(changed))))
      area = null
    }
  }
  if (removing && id != null) AlertDialog(
    onDismissRequest = { removing = false },
    title = { Text(w("detectors.remove_title", "Remove {name}?", "name" to (detector?.detectorName ?: ""))) },
    text = { Text(w("detectors.remove_text", "It stops looking. Its recordings stay.")) },
    confirmButton = { Button(onClick = { attempt.run { session.api.removeDetector(id); removing = false; back() } }) { Text(w("detectors.remove", "Remove detector")) } },
    dismissButton = { TextButton(onClick = { removing = false }) { Text(w("common.cancel", "Cancel")) } },
  )
}

private val pretty = kotlinx.serialization.json.Json { prettyPrint = true }

/** Draws the part of a camera's picture a detection must be in: tap the corners. */
@Composable
private fun AreaDialog(camera: String, start: List<List<Double>>, close: () -> Unit, save: (List<List<Double>>) -> Unit) {
  val session = LocalSession.current
  val points = remember { mutableStateListOf<List<Double>>().apply { addAll(start) } }
  DisposableEffect(camera) {
    session.watch("area", listOf(camera))
    onDispose { session.unwatch("area") }
  }
  AlertDialog(
    onDismissRequest = close,
    title = { Text(w("area.title", "Where to look")) },
    text = {
      Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(w("area.text", "Tap the corners of the part to watch. A detection counts when the middle of its box is inside."))
        Box {
          LivePicture(camera, Modifier.fillMaxWidth())
          Canvas(Modifier.matchParentSize().pointerInput(Unit) {
            detectTapGestures { at -> points.add(listOf((at.x / size.width).toDouble().coerceIn(0.0, 1.0), (at.y / size.height).toDouble().coerceIn(0.0, 1.0))) }
          }) {
            if (points.isEmpty()) return@Canvas
            val path = Path().apply {
              points.forEachIndexed { i, (x, y) ->
                val p = Offset((x * size.width).toFloat(), (y * size.height).toFloat())
                if (i == 0) moveTo(p.x, p.y) else lineTo(p.x, p.y)
              }
              if (points.size > 2) close()
            }
            drawPath(path, Color(0x5566BB6A))
            drawPath(path, Color(0xFF66BB6A), style = Stroke(2.dp.toPx()))
            points.forEach { (x, y) -> drawCircle(Color.White, 4.dp.toPx(), Offset((x * size.width).toFloat(), (y * size.height).toFloat())) }
          }
        }
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
          OutlinedButton(onClick = { points.removeLastOrNull() }, enabled = points.isNotEmpty()) { Text(w("area.undo", "Undo a corner")) }
          OutlinedButton(onClick = { points.clear() }) { Text(w("area.whole", "The whole picture")) }
        }
      }
    },
    confirmButton = { Button(onClick = { save(points.toList()) }, enabled = points.size != 1 && points.size != 2) { Text(w("common.done", "Done")) } },
    dismissButton = { TextButton(onClick = close) { Text(w("common.cancel", "Cancel")) } },
  )
}
