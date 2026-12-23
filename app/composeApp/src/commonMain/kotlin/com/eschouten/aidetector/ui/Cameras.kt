package com.eschouten.aidetector.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Search
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.PrimaryTabRow
import androidx.compose.material3.Tab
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
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.api.CameraChange
import com.eschouten.aidetector.api.CameraSearch
import com.eschouten.aidetector.api.Connection
import com.eschouten.aidetector.api.Found
import com.eschouten.aidetector.api.Stream
import com.eschouten.aidetector.api.WatchState
import com.eschouten.aidetector.api.addCamera
import com.eschouten.aidetector.api.changeCamera
import com.eschouten.aidetector.api.checkCamera
import com.eschouten.aidetector.api.checkPicture
import com.eschouten.aidetector.api.connectCamera
import com.eschouten.aidetector.api.history
import com.eschouten.aidetector.api.removeCamera
import com.eschouten.aidetector.api.searchCameras

@Composable
fun CamerasPage(back: () -> Unit) {
  val navigator = LocalNavigator.current
  Page(w("cameras.title", "Cameras"), back, actions = {
    IconButton(onClick = { navigator.open(Route.CameraEdit(null)) }) { Icon(Icons.Default.Add, w("cameras.add", "Add a camera")) }
  }) {
    CameraList { navigator.open(Route.CameraEdit(it)) }
    Button(onClick = { navigator.open(Route.CameraEdit(null)) }) { Text(w("cameras.add", "Add a camera")) }
  }
}

/** The saved cameras, each with its picture, to open. */
@Composable
fun CameraList(open: (String) -> Unit) {
  val session = LocalSession.current
  val cameras by session.cameras.collectAsState()
  val status by session.status.collectAsState()
  DisposableEffect(cameras) {
    session.watch("camera list", cameras.map { it.id })
    onDispose { session.unwatch("camera list") }
  }
  if (cameras.isEmpty()) Note(w("cameras.none", "No camera yet."))
  cameras.forEach { camera ->
    val (tone, state) = cameraState(status?.cameras?.find { it.id == camera.id })
    Row(Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp)).clickable { open(camera.id) },
      verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
      LivePicture(camera.id, Modifier.width(120.dp))
      Column(Modifier.weight(1f)) {
        Text(camera.name, style = MaterialTheme.typography.titleMedium)
        Text(state, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Text(w.count("cameras.detectors", camera.detectors.size, "{n} detector", "{n} detectors"),
          style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
      }
    }
  }
}

/**
 * A camera: found on the network, a device's address and login, or a stream address typed; saved
 * once it showed a picture.
 */
@Composable
fun CameraEditPage(id: String?, back: () -> Unit) {
  val session = LocalSession.current
  val cameras by session.cameras.collectAsState()
  val saved = cameras.find { it.id == id }
  var removing by remember { mutableStateOf(false) }
  val attempt = rememberAttempt()
  Page(saved?.name ?: w("cameras.add", "Add a camera"), back, actions = {
    if (saved != null) IconButton(onClick = { removing = true }) { Icon(Icons.Default.Delete, w("cameras.remove", "Remove camera")) }
  }) {
    CameraForm(id) { back() }
  }
  if (removing && saved != null) AlertDialog(
    onDismissRequest = { removing = false },
    title = { Text(w("cameras.remove_title", "Remove {name}?", "name" to saved.name)) },
    text = { Text(w("cameras.remove_text", "Its detectors stop watching it. Its recordings stay.")) },
    confirmButton = { Button(onClick = { attempt.run { session.api.removeCamera(saved.id); removing = false; back() } }) { Text(w("cameras.remove", "Remove camera")) } },
    dismissButton = { TextButton(onClick = { removing = false }) { Text(w("common.cancel", "Cancel")) } },
  )
}

/** Adds a camera, or changes camera [id]; [saved] gets its ID. Also the first step of setup. */
@Composable
fun CameraForm(id: String?, saved: (String) -> Unit) {
  val session = LocalSession.current
  val cameras by session.cameras.collectAsState()
  val existing = cameras.find { it.id == id }
  var name by remember(existing) { mutableStateOf(existing?.name.orEmpty()) }
  var typed by remember { mutableStateOf(existing?.onvif == null && existing != null) }
  var connection by remember(existing) { mutableStateOf(Connection(address = existing?.onvif?.address.orEmpty(), profile = existing?.onvif?.profile)) }
  var stream by remember { mutableStateOf<Stream?>(null) }
  var check by remember { mutableStateOf<String?>(null) }
  val attempt = rememberAttempt()
  val search = rememberAttempt()
  var found by remember { mutableStateOf<CameraSearch?>(null) }

  fun connect() = attempt.run(false) {
    val answer = session.api.connectCamera(connection)
    stream = answer
    check = session.api.checkCamera(answer.source).id
  }

  if (existing == null) Section(w("camera.find", "Cameras on this network")) {
    Text(w("camera.find_text", "Most cameras tell where they are. Choose one, then give its login."), color = MaterialTheme.colorScheme.onSurfaceVariant)
    OutlinedButton(onClick = { search.run(false) { found = session.api.searchCameras() } }, enabled = !search.busy) {
      Icon(Icons.Default.Search, null); Gap(4); Text(if (search.busy) w("camera.searching", "Looking…") else w("camera.search", "Look for cameras"))
    }
    found?.let { result ->
      if (result.cameras.isEmpty()) Text(w("camera.none_found", "None found. Type its address below."))
      FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        result.cameras.forEach { camera: Found ->
          FilterChip(connection.address == camera.address, {
            typed = false
            connection = connection.copy(address = camera.address)
            if (name.isBlank()) name = camera.name
          }, label = { Text("${camera.name} · ${camera.address}") })
        }
      }
      if (!result.complete) Text(w("camera.search_incomplete", "Not every part of the network could be searched."), style = MaterialTheme.typography.bodySmall)
    }
    ProblemNote(search.problem)
  }
  Section(w("camera.connection", "Connection")) {
    PrimaryTabRow(if (typed) 1 else 0) {
      Tab(!typed, { typed = false }, text = { Text(w("camera.device", "Camera's address")) })
      Tab(typed, { typed = true }, text = { Text(w("camera.stream", "Stream address")) })
    }
    if (typed) OutlinedTextField(connection.stream.ifEmpty { existing?.source.orEmpty() }, { connection = connection.copy(stream = it) }, Modifier.fillMaxWidth(),
      label = { Text(w("camera.stream_field", "rtsp://…")) }, singleLine = true)
    else OutlinedTextField(connection.address, { connection = connection.copy(address = it) }, Modifier.fillMaxWidth(),
      label = { Text(w("camera.address", "Address, such as 192.168.1.20")) }, singleLine = true)
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
      OutlinedTextField(connection.username, { connection = connection.copy(username = it) }, Modifier.weight(1f),
        label = { Text(w("camera.username", "User name")) }, singleLine = true)
      OutlinedTextField(connection.password, { connection = connection.copy(password = it) }, Modifier.weight(1f),
        label = { Text(w("camera.password", "Password")) }, singleLine = true, visualTransformation = PasswordVisualTransformation(),
        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password))
    }
    stream?.profiles?.takeIf { it.size > 1 }?.let { profiles ->
      Text(w("camera.profile", "Which stream"), style = MaterialTheme.typography.labelLarge)
      Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        profiles.forEach { profile ->
          FilterChip((connection.profile ?: stream?.onvif?.profile) == profile.token, {
            connection = connection.copy(profile = profile.token)
            connect()
          }, label = { Text(profile.name) })
        }
      }
    }
    Button(onClick = { connect() }, enabled = !attempt.busy && (if (typed) connection.stream.isNotBlank() else connection.address.isNotBlank())) {
      Text(if (attempt.busy) w("camera.connecting_now", "Connecting…") else w("camera.connect", "Connect"))
    }
    if (!typed) Text(w("camera.onvif_hint", "The camera must have ONVIF on; some call it Integration or Open Network Video."),
      style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
    ProblemNote(attempt.problem)
  }
  check?.let { checked ->
    Section(w("camera.picture", "Its picture")) {
      RemoteImage(session.api.checkPicture(checked), null, Modifier.fillMaxWidth().aspectRatio(16f / 9f).clip(RoundedCornerShape(12.dp)), ContentScale.Fit)
    }
  }
  Section {
    OutlinedTextField(name, { name = it }, Modifier.fillMaxWidth(), label = { Text(w("camera.name", "Name, such as Calving pen")) }, singleLine = true)
    val ready = name.isNotBlank() && (check != null || existing != null)
    Button(onClick = {
      attempt.run {
        val change = CameraChange(name.trim(), stream?.source ?: existing!!.source, check, stream?.onvif ?: existing?.onvif.takeIf { stream == null })
        val result = if (existing == null) session.api.addCamera(change) else session.api.changeCamera(existing.id, change)
        saved(result.id)
      }
    }, enabled = ready && !attempt.busy) { Text(w("common.save", "Save")) }
    if (existing == null && check == null) Text(w("camera.save_hint", "Connect first: a camera is saved once it showed its picture."),
      style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
  }
}

/** When each camera was watched over the last hours, with what it recorded. */
@Composable
fun HistoryPage(back: () -> Unit) {
  var hours by remember { mutableStateOf(24) }
  val history = rememberLoad(hours) { history(hours) }
  val navigator = LocalNavigator.current
  Page(w("history.title", "Camera history"), back) {
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
      FilterChip(hours == 1, { hours = 1 }, label = { Text(w("history.hour", "Last hour")) })
      FilterChip(hours == 24, { hours = 24 }, label = { Text(w("history.day", "Last day")) })
      FilterChip(hours == 168, { hours = 168 }, label = { Text(w("history.week", "Last week")) })
    }
    Loaded(history) { known ->
      val since = instantOf(known.since)?.toEpochMilliseconds() ?: 0
      val until = instantOf(known.until)?.toEpochMilliseconds() ?: 1
      fun at(text: String) = (((instantOf(text)?.toEpochMilliseconds() ?: since) - since).toFloat() / (until - since)).coerceIn(0f, 1f)
      Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        Legend(WatchState.Watched); Legend(WatchState.Connecting); Legend(WatchState.Offline); Legend(WatchState.Paused)
      }
      known.cameras.forEach { camera ->
        Section(camera.name) {
          Canvas(Modifier.fillMaxWidth().height(28.dp).clip(RoundedCornerShape(6.dp))) {
            drawRect(Color.Gray.copy(alpha = 0.2f))
            camera.stretches.forEach { stretch ->
              val from = at(stretch.since) * size.width
              val to = at(stretch.until) * size.width
              drawRect(watchColour(stretch.state), Offset(from, 0f), Size((to - from).coerceAtLeast(1f), size.height))
            }
            camera.recordings.forEach { recording ->
              drawRect(Color.White, Offset(at(recording.start) * size.width, 0f), Size(2.dp.toPx(), size.height))
            }
          }
          Row {
            Text(moment(known.since), Modifier.weight(1f), style = MaterialTheme.typography.labelSmall)
            Text(moment(known.until), style = MaterialTheme.typography.labelSmall)
          }
          if (camera.recordings.isNotEmpty()) TextButton(onClick = { navigator.goOpen(Part.Recordings, Route.Recordings) }) {
            Text(w.count("history.recordings", camera.recordings.size, "{n} recording", "{n} recordings"))
          }
        }
      }
    }
  }
}

@Composable
private fun Legend(state: WatchState) {
  Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
    Box(Modifier.width(12.dp).height(12.dp).clip(RoundedCornerShape(3.dp)).background(watchColour(state)))
    Text(when (state) {
      WatchState.Watched -> w("history.watched", "Watched")
      WatchState.Connecting -> w("history.connecting", "Connecting")
      WatchState.Offline -> w("history.offline", "Offline")
      WatchState.Paused -> w("history.paused", "Paused")
      WatchState.Stopped -> w("history.stopped", "Stopped")
    }, style = MaterialTheme.typography.labelMedium)
  }
}

private fun watchColour(state: WatchState) = when (state) {
  WatchState.Watched -> Color(0xFF2E9E3A)
  WatchState.Connecting -> Color(0xFF7FA7D9)
  WatchState.Offline -> Color(0xFFD9534F)
  WatchState.Paused -> Color(0xFFB0B0B0)
  WatchState.Stopped -> Color(0xFF707070)
}
