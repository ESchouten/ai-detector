package com.eschouten.aidetector.ui

import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.Canvas
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.Checkbox
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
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
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.api.FoundSystem
import com.eschouten.aidetector.api.IdentityChange
import com.eschouten.aidetector.api.IdentityChoice
import com.eschouten.aidetector.api.PlaceChange
import com.eschouten.aidetector.api.ProviderChange
import com.eschouten.aidetector.api.ProviderProblem
import com.eschouten.aidetector.api.Watched
import com.eschouten.aidetector.api.addConnection
import com.eschouten.aidetector.api.agrigate
import com.eschouten.aidetector.api.changeConnection
import com.eschouten.aidetector.api.chooseReaderCameras
import com.eschouten.aidetector.api.connectAgrigate
import com.eschouten.aidetector.api.connections
import com.eschouten.aidetector.api.findAgrigate
import com.eschouten.aidetector.api.followIdentity
import com.eschouten.aidetector.api.identityExport
import com.eschouten.aidetector.api.identityExportCount
import com.eschouten.aidetector.api.identityPresets
import com.eschouten.aidetector.api.markPlace
import com.eschouten.aidetector.api.readerCameras
import com.eschouten.aidetector.api.removeConnection
import com.eschouten.aidetector.api.removeName
import com.eschouten.aidetector.api.stopIdentity
import com.eschouten.aidetector.api.testConnection
import kotlinx.coroutines.launch
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonPrimitive

private fun JsonObject.text(key: String) = (this[key] as? JsonPrimitive)?.contentOrNull

/** The AI services a detector can ask to look again, each by its model and key. */
@Composable
fun ConnectionsPage(back: () -> Unit) {
  val session = LocalSession.current
  val settings by session.settings.collectAsState()
  val connections = rememberLoad(settings) { connections() }
  var editing by remember { mutableStateOf<JsonObject?>(null) }
  Page(w("connections.title", "AI check"), back) {
    Text(w("connections.text", "Before an alert goes, an AI can look at the pictures and say whether it is right. That needs an account with an AI service, such as Google Gemini or OpenRouter, and its key."),
      color = MaterialTheme.colorScheme.onSurfaceVariant)
    Loaded(connections) { all ->
      all.forEach { connection ->
        Card(Modifier.fillMaxWidth()) {
          Row(Modifier.padding(12.dp), verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
              Text(connection.text("name") ?: models(connection), style = MaterialTheme.typography.titleSmall)
              Text(models(connection), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            TextButton(onClick = { editing = connection }) { Text(w("common.change", "Change")) }
          }
        }
      }
    }
    val open = editing
    if (open != null) ConnectionForm(open) { editing = null; connections.reload() }
    else OutlinedButton(onClick = { editing = JsonObject(emptyMap()) }) { Text(w("connections.add", "Add an AI service")) }
  }
}

private fun models(connection: JsonObject): String = when (val model = connection["model"]) {
  is JsonArray -> model.joinToString(", ") { it.jsonPrimitive.content }
  is JsonPrimitive -> model.content
  else -> ""
}

@Composable
private fun ConnectionForm(connection: JsonObject, done: () -> Unit) {
  val session = LocalSession.current
  val attempt = rememberAttempt()
  val id = connection.text("id")
  var name by remember { mutableStateOf(connection.text("name").orEmpty()) }
  var model by remember { mutableStateOf(models(connection)) }
  var key by remember { mutableStateOf(connection.text("key").orEmpty()) }
  var url by remember { mutableStateOf(connection.text("url").orEmpty()) }
  var tested by remember { mutableStateOf(false) }
  fun made(): JsonObject {
    val list = model.split(',').map { it.trim() }.filter { it.isNotEmpty() }
    val fields = (connection - "id").toMutableMap()
    fields["model"] = if (list.size == 1) JsonPrimitive(list.single()) else JsonArray(list.map(::JsonPrimitive))
    if (name.isBlank()) fields.remove("name") else fields["name"] = JsonPrimitive(name.trim())
    if (key.isBlank()) fields.remove("key") else fields["key"] = JsonPrimitive(key.trim())
    if (url.isBlank()) fields.remove("url") else fields["url"] = JsonPrimitive(url.trim())
    return JsonObject(fields)
  }
  Card(Modifier.fillMaxWidth()) {
    Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
      OutlinedTextField(model, { model = it; tested = false }, Modifier.fillMaxWidth(), singleLine = true,
        label = { Text(w("connections.model", "Model")) },
        supportingText = { Text(w("connections.model_text", "The service, a slash, and the model there. Several, with commas, are tried in turn.")) })
      OutlinedTextField(key, { key = it; tested = false }, Modifier.fillMaxWidth(), singleLine = true,
        label = { Text(w("connections.key", "Key")) }, visualTransformation = PasswordVisualTransformation())
      OutlinedTextField(url, { url = it; tested = false }, Modifier.fillMaxWidth(), singleLine = true,
        label = { Text(w("connections.url", "Address, for a service of your own (optional)")) })
      OutlinedTextField(name, { name = it }, Modifier.fillMaxWidth(), singleLine = true, label = { Text(w("connections.name", "Name (optional)")) })
      FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        OutlinedButton(onClick = { attempt.run(false) { session.api.testConnection(made()); tested = true } }, enabled = !attempt.busy && model.isNotBlank()) {
          Text(if (attempt.busy) w("connections.testing", "Asking…") else w("connections.test", "Try it"))
        }
        Button(onClick = { attempt.run { if (id == null) session.api.addConnection(made()) else session.api.changeConnection(id, made()); done() } },
          enabled = model.isNotBlank()) { Text(w("common.save", "Save")) }
        if (id != null) TextButton(onClick = { attempt.run { session.api.removeConnection(id); done() } }) { Text(w("common.remove", "Remove")) }
        TextButton(onClick = done) { Text(w("common.cancel", "Cancel")) }
      }
      if (tested) Note(w("connections.works", "It answered."))
      ProblemNote(attempt.problem)
    }
  }
}

/** Agrigate, which says who leaves each milking robot, so the detector learns their names. */
@Composable
fun AgrigatePage(back: () -> Unit) {
  val session = LocalSession.current
  val navigator = LocalNavigator.current
  val settings by session.settings.collectAsState()
  val state = rememberLoad(settings) { agrigate() }
  val attempt = rememberAttempt()
  val search = rememberAttempt()
  var found by remember { mutableStateOf<List<FoundSystem>?>(null) }
  Page(w("agrigate.title", "Agrigate"), back) {
    Text(w("agrigate.text", "Agrigate reads the milking robots and feeders. Connected, it tells the detector who comes out of each, so cows get their names by themselves."),
      color = MaterialTheme.colorScheme.onSurfaceVariant)
    Loaded(state) { known ->
      var url by remember(known) { mutableStateOf(known?.url.orEmpty()) }
      var token by remember(known) { mutableStateOf(known?.token.orEmpty()) }
      Section(w("agrigate.connection", "Connection")) {
        OutlinedButton(onClick = { search.run(false) { found = session.api.findAgrigate() } }, enabled = !search.busy) {
          Text(if (search.busy) w("camera.searching", "Looking…") else w("agrigate.find", "Find Agrigate"))
        }
        found?.let { systems ->
          if (systems.isEmpty()) Text(w("agrigate.none", "Not found on this computer or its network. Type its address."))
          FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            systems.forEach { system -> FilterChip(url == system.url, { url = system.url }, label = { Text(system.url) }) }
          }
        }
        OutlinedTextField(url, { url = it }, Modifier.fillMaxWidth(), singleLine = true, label = { Text(w("agrigate.url", "Address, such as http://192.168.1.10:8080")) })
        OutlinedTextField(token, { token = it }, Modifier.fillMaxWidth(), singleLine = true, label = { Text(w("agrigate.token", "Token, if it asks for one")) },
          visualTransformation = PasswordVisualTransformation())
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
          Button(onClick = { attempt.run { session.api.connectAgrigate(ProviderChange(url.trim(), token.trim())) } }, enabled = url.startsWith("http")) {
            Text(w("agrigate.connect", "Connect"))
          }
          if (known != null) TextButton(onClick = { attempt.run { session.api.connectAgrigate(null) } }) { Text(w("agrigate.disconnect", "Disconnect")) }
        }
        when (known?.problem) {
          ProviderProblem.Unreachable -> Note(w("agrigate.unreachable", "Agrigate does not answer at this address."), warning = true)
          ProviderProblem.Token -> Note(w("agrigate.bad_token", "Agrigate refuses this token."), warning = true)
          null -> if (known != null) Note(w.count("agrigate.connected", known.places.count { it.connected }, "Connected: {n} place", "Connected: {n} places"))
        }
        ProblemNote(attempt.problem ?: search.problem)
      }
      if (known != null && known.places.isNotEmpty()) Section(w("agrigate.places", "Robots on cameras")) {
        Text(w("agrigate.places_text", "Say which camera sees each robot, and where cows come out."), color = MaterialTheme.colorScheme.onSurfaceVariant)
        Button(onClick = { navigator.open(Route.Places) }) { Text(w("agrigate.open_places", "Robots and cameras")) }
      }
    }
  }
}

/** Each place of Agrigate's on the cameras that see it, with where individuals come out: found by
 *  the detector, or a point tapped. */
@Composable
fun PlacesPage(back: () -> Unit) {
  val session = LocalSession.current
  val cameras by session.cameras.collectAsState()
  val settings by session.settings.collectAsState()
  val state = rememberLoad(settings) { agrigate() }
  val attempt = rememberAttempt()
  var marking by remember { mutableStateOf<Pair<String, String>?>(null) }
  DisposableEffect(cameras) {
    session.watch("places", cameras.map { it.id })
    onDispose { session.unwatch("places") }
  }
  Page(w("places.title", "Robots and cameras"), back) {
    ProblemNote(attempt.problem)
    Loaded(state) { known ->
      known?.places.orEmpty().forEach { place ->
        Section(place.name) {
          place.program?.let { Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant) }
          cameras.forEach { camera ->
            val on = place.cameras[camera.id]
            Column {
              Row(verticalAlignment = Alignment.CenterVertically) {
                Checkbox(on != null, { checked ->
                  attempt.run { session.api.markPlace(PlaceChange(camera.id, place.name, if (checked) JsonPrimitive("auto") else JsonNull)) }
                })
                Text(camera.name, Modifier.weight(1f))
                if (on != null) TextButton(onClick = { marking = camera.id to place.name }) { Text(w("places.mark", "Tap where they come out")) }
              }
              if (on != null) Text(
                when {
                  on.marked -> w("places.marked", "Marked by hand.")
                  on.exit != null -> w("places.found", "Found by the detector.")
                  else -> w.count("places.looking", on.counted, "Looking where they come out: {n} seen so far.", "Looking where they come out: {n} seen so far.")
                } + (on.tally?.let { " " + w("places.tally", "Named {named} of the last {left} that left.", "named" to it.named, "left" to it.left) } ?: ""),
                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
              )
            }
          }
        }
      }
    }
  }
  marking?.let { (camera, place) ->
    androidx.compose.material3.AlertDialog(
      onDismissRequest = { marking = null },
      title = { Text(w("places.mark_title", "Where do they come out of {place}?", "place" to place)) },
      text = {
        Box {
          LivePicture(camera, Modifier.fillMaxWidth())
          Canvas(Modifier.matchParentSize().pointerInput(camera, place) {
            detectTapGestures { at ->
              val point = JsonArray(listOf(JsonPrimitive((at.x / size.width).toDouble()), JsonPrimitive((at.y / size.height).toDouble())))
              attempt.run { session.api.markPlace(PlaceChange(camera, place, point)); marking = null }
            }
          }) {}
        }
      },
      confirmButton = {
        TextButton(onClick = { attempt.run { session.api.markPlace(PlaceChange(camera, place, JsonPrimitive("auto"))); marking = null } }) {
          Text(w("places.auto", "Let the detector find it"))
        }
      },
      dismissButton = { TextButton(onClick = { marking = null }) { Text(w("common.cancel", "Cancel")) } },
    )
  }
}

/** Recognising individuals: which preset, on which cameras, which read ear numbers, and the names. */
@Composable
fun RecognitionPage(back: () -> Unit) {
  val session = LocalSession.current
  val settings by session.settings.collectAsState()
  val presets = rememberLoad(settings) { identityPresets() }
  Page(w("recognition.title", "Recognising"), back) {
    Loaded(presets) { all ->
      all.forEach { choice -> IdentityPresetCard(choice) { presets.reload() } }
      all.mapNotNull { it.kind.takeIf { _ -> it.followed != null } }.distinct().forEach { kind -> Readers(kind) }
      if (all.any { it.followed != null }) Names(all.first { it.followed != null }.kind)
    }
  }
}

@Composable
private fun IdentityPresetCard(choice: IdentityChoice, changed: () -> Unit) {
  val session = LocalSession.current
  val cameras by session.cameras.collectAsState()
  val attempt = rememberAttempt()
  val followed = choice.followed
  var watched by remember(followed) { mutableStateOf(followed?.watched?.keys.orEmpty()) }
  fun follow(mode: String? = followed?.mode, auto: Boolean = followed?.autoUpdate ?: true, on: Set<String> = watched) = attempt.run {
    session.api.followIdentity(IdentityChange(choice.id, mode, auto, if (choice.cameras) on.associateWith { Watched() } else null))
    changed()
  }
  Section(presetName(choice.id)) {
    presetPurpose(choice.id)?.let { Text(it, color = MaterialTheme.colorScheme.onSurfaceVariant) }
    SettingSwitch(w("recognition.on", "Recognise them"), null, followed != null) { on ->
      if (on) follow() else attempt.run { session.api.stopIdentity(choice.kind); changed() }
    }
    if (followed != null) {
      if (choice.modes.isNotEmpty()) FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        FilterChip(followed.mode == null, { follow(mode = null) }, label = { Text(w("mode.standard", "standard")) })
        choice.modes.forEach { mode -> FilterChip(followed.mode == mode, { follow(mode = mode) }, label = { Text(modeName(mode)) }) }
      }
      if (choice.cameras) {
        Text(w("recognition.cameras", "On these cameras"), style = MaterialTheme.typography.labelLarge)
        cameras.forEach { camera ->
          Row(verticalAlignment = Alignment.CenterVertically) {
            Checkbox(camera.id in watched, { on -> watched = if (on) watched + camera.id else watched - camera.id; follow(on = watched) })
            Text(camera.name)
          }
        }
      }
      SettingSwitch(w("detector.auto_update", "Follow new versions of the preset"), null, followed.autoUpdate) { follow(auto = it) }
    }
    ProblemNote(attempt.problem)
  }
}

/** The cameras where ear numbers are read, which name individuals by themselves. */
@Composable
private fun Readers(kind: String) {
  val session = LocalSession.current
  val cameras by session.cameras.collectAsState()
  val readers = rememberLoad(kind) { readerCameras(kind) }
  val attempt = rememberAttempt()
  val chosen = readers.value ?: return
  Section(w("readers.title", "Reading ear numbers")) {
    Text(w("readers.text", "On a camera close enough to read the numbers on ear tags, a {kind} gets its number as name by itself.", "kind" to kindName(kind).lowercase()),
      color = MaterialTheme.colorScheme.onSurfaceVariant)
    cameras.forEach { camera ->
      Row(verticalAlignment = Alignment.CenterVertically) {
        Checkbox(camera.id in chosen, { on ->
          attempt.run(false) { session.api.chooseReaderCameras(kind, if (on) chosen + camera.id else chosen - camera.id); readers.reload() }
        })
        Text(camera.name)
      }
    }
    ProblemNote(attempt.problem)
  }
}

/** The names given: to take along for training a model, or to take off all at once. */
@Composable
private fun Names(kind: String) {
  val session = LocalSession.current
  val platform = LocalPlatform.current
  val count = rememberLoad { identityExportCount() }
  val attempt = rememberAttempt()
  val scope = androidx.compose.runtime.rememberCoroutineScope()
  var removing by remember { mutableStateOf(false) }
  Section(w("names.title", "Names")) {
    count.value?.let { Text(w.count("names.export_count", it, "{n} named sighting to train a model with", "{n} named sightings to train a model with")) }
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
      OutlinedButton(onClick = { scope.launch { platform.download(session.api, session.api.identityExport(), "identities.zip") } }) { Text(w("names.export", "Download for training")) }
      TextButton(onClick = { removing = true }) { Text(w("names.remove_all", "Take all names off")) }
    }
    ProblemNote(attempt.problem)
  }
  if (removing) androidx.compose.material3.AlertDialog(
    onDismissRequest = { removing = false },
    title = { Text(w("names.remove_title", "Take every name off?")) },
    text = { Text(w("names.remove_text", "Sightings stay, without names. This cannot be undone.")) },
    confirmButton = { Button(onClick = { attempt.run { session.api.removeName(kind, null); removing = false } }) { Text(w("names.remove_all", "Take all names off")) } },
    dismissButton = { TextButton(onClick = { removing = false }) { Text(w("common.cancel", "Cancel")) } },
  )
}
