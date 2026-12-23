package com.eschouten.aidetector.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Checkbox
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.api.Api
import com.eschouten.aidetector.api.ApiProblem
import com.eschouten.aidetector.api.ServerAddress
import com.eschouten.aidetector.api.TaskChoice
import com.eschouten.aidetector.api.chooseTasks
import com.eschouten.aidetector.api.detectors
import com.eschouten.aidetector.api.pair
import com.eschouten.aidetector.api.startMonitoring
import com.eschouten.aidetector.api.tasks
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull

/** Setup in three steps: the cameras, what to do on each, and who is told. [done] once it watches. */
@Composable
fun SetupScreen(done: () -> Unit) {
  val session = LocalSession.current
  val cameras by session.cameras.collectAsState()
  var step by remember { mutableStateOf(1) }
  var adding by remember { mutableStateOf(false) }
  Page(w("setup.title", "Set up AI Detector")) {
    Row(horizontalArrangement = Arrangement.spacedBy(16.dp)) {
      StepLabel(1, step, w("setup.step1", "Cameras"))
      StepLabel(2, step, w("setup.step2", "What to look for"))
      StepLabel(3, step, w("setup.step3", "Who is told"))
    }
    when (step) {
      1 -> {
        Section(w("setup.cameras", "Your cameras")) {
          CameraList { }
          if (!adding && cameras.isNotEmpty()) OutlinedButton(onClick = { adding = true }) { Text(w("cameras.add", "Add a camera")) }
        }
        if (adding || cameras.isEmpty()) CameraForm(null) { adding = false }
        if (cameras.isEmpty()) Section(w("setup.restore", "Set up before?")) { RestoreBackup { } }
        Button(onClick = { step = 2 }, enabled = cameras.isNotEmpty()) { Text(w("common.next", "Next")) }
      }
      2 -> Tasks(back = { step = 1 }) { step = 3 }
      else -> Told(back = { step = 2 }, done)
    }
  }
}

@Composable
private fun StepLabel(number: Int, current: Int, title: String) {
  Text("$number. $title", style = MaterialTheme.typography.labelLarge,
    color = if (number == current) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant)
}

/** What setup offers on each camera, as ticks: heat, calving, recognising. */
@Composable
private fun Tasks(back: () -> Unit, next: () -> Unit) {
  val session = LocalSession.current
  val cameras by session.cameras.collectAsState()
  val tasks = rememberLoad { tasks() }
  val attempt = rememberAttempt()
  val ticked = remember { mutableStateMapOf<String, Set<String>>() }
  LaunchedEffect(tasks.value) { tasks.value?.forEach { task -> ticked.getOrPut(task.id) { task.cameras.toSet() } } }
  Loaded(tasks) { all ->
    all.groupBy { it.kind }.forEach { (kind, offered) ->
      Section(kindPlural(kind)) {
        offered.forEach { task ->
          Text(taskName(task.id), style = MaterialTheme.typography.titleSmall)
          presetPurpose(task.preset)?.let { Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant) }
          cameras.forEach { camera ->
            val on = camera.id in ticked[task.id].orEmpty()
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
              Checkbox(on, { checked -> ticked[task.id] = if (checked) ticked[task.id].orEmpty() + camera.id else ticked[task.id].orEmpty() - camera.id })
              Text(camera.name)
            }
          }
        }
      }
    }
    ProblemNote(attempt.problem)
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
      TextButton(onClick = back) { Text(w("common.back", "Back")) }
      Button(onClick = {
        attempt.run {
          session.api.chooseTasks(all.map { TaskChoice(it.preset, it.identity, ticked[it.id].orEmpty().toList()) })
          next()
        }
      }, enabled = !attempt.busy && ticked.values.any { it.isNotEmpty() }) {
        Text(if (attempt.busy) w("setup.downloading", "Getting it ready…") else w("common.next", "Next"))
      }
    }
  }
}

@Composable
private fun taskName(id: String): String = when (id) {
  "heat" -> w("task.heat", "In heat")
  "calving" -> w("task.calving", "Calving")
  "recognise" -> w("task.recognise", "Who is who")
  else -> id
}

/** Who gets the alerts, chosen once for every detector, and then it starts. */
@Composable
private fun Told(back: () -> Unit, done: () -> Unit) {
  val session = LocalSession.current
  val settings by session.settings.collectAsState()
  val detectors = rememberLoad(settings) { detectors() }
  val attempt = rememberAttempt()
  var telegram by remember { mutableStateOf(false) }
  var connected by remember { mutableStateOf(false) }
  val ids = detectors.value.orEmpty().mapNotNull { (it["id"] as? JsonPrimitive)?.contentOrNull }
  Section(w("setup.telegram", "A message in Telegram")) {
    if (connected) Note(w("setup.telegram_done", "Telegram is connected."))
    else if (telegram) TelegramPairing(ids, { telegram = false }) { telegram = false; connected = true }
    else OutlinedButton(onClick = { telegram = true }) { Text(w("alerts.add_telegram", "Add a Telegram chat")) }
  }
  AlarmSection(detectors.value.orEmpty())
  Text(w("setup.later", "Both can be changed later in Settings, Alerts."), color = MaterialTheme.colorScheme.onSurfaceVariant)
  ProblemNote(attempt.problem)
  Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
    TextButton(onClick = back) { Text(w("common.back", "Back")) }
    Button(onClick = { attempt.run { session.api.startMonitoring(); done() } }) { Text(w("setup.start", "Start monitoring")) }
  }
}

/** On a device the server does not know yet: the code that Settings, Phones and computers shows. */
@Composable
fun PairScreen(address: ServerAddress, paired: (ServerAddress?) -> Unit) {
  val session = LocalSession.current
  val platform = LocalPlatform.current
  val attempt = rememberAttempt()
  var code by remember { mutableStateOf("") }
  val name = deviceName(platform)
  Centered {
    Text(w("pair.title", "Pair this device"), style = MaterialTheme.typography.headlineSmall)
    Text(w("pair.text", "On the detector's computer, open Settings, Phones and computers, and show a code. Type it here."),
      color = MaterialTheme.colorScheme.onSurfaceVariant)
    CodeField(code) { code = it }
    Button(onClick = {
      attempt.run(false) {
        val key = session.api.pair(code, name).key
        if (platform.place == Place.Phone) paired(address.copy(key = key)) else session.refreshAccess()
      }
    }, enabled = code.length == 6 && !attempt.busy) { Text(w("pair.button", "Pair")) }
    ProblemNote(attempt.problem)
    if (platform.place == Place.Phone) TextButton(onClick = { paired(null) }) { Text(w("pair.other", "Another detector")) }
  }
}

/** On a phone before it knows a server: its address and a code. */
@Composable
fun ConnectScreen(paired: (ServerAddress?) -> Unit) {
  val platform = LocalPlatform.current
  var address by remember { mutableStateOf("aidetector.local") }
  var code by remember { mutableStateOf("") }
  var busy by remember { mutableStateOf(false) }
  var problem by remember { mutableStateOf<ApiProblem?>(null) }
  val name = deviceName(platform)
  LaunchedEffect(busy) {
    if (!busy) return@LaunchedEffect
    val url = address.trim().let { if (it.startsWith("http")) it else "http://$it" }.trimEnd('/')
    val api = Api(ServerAddress(url))
    try {
      paired(ServerAddress(url, api.pair(code, name).key))
    } catch (failure: ApiProblem) {
      problem = failure
    } finally {
      api.close()
      busy = false
    }
  }
  Centered {
    Text(w("connect.title", "Connect to your detector"), style = MaterialTheme.typography.headlineSmall)
    Text(w("connect.text", "On the detector's computer, open Settings, Phones and computers. It shows its address and a code."),
      color = MaterialTheme.colorScheme.onSurfaceVariant)
    OutlinedTextField(address, { address = it }, Modifier.fillMaxWidth(), singleLine = true,
      label = { Text(w("connect.address", "Address")) }, keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri))
    CodeField(code) { code = it }
    Button(onClick = { problem = null; busy = true }, enabled = address.isNotBlank() && code.length == 6 && !busy) { Text(w("pair.button", "Pair")) }
    problem?.let { ProblemNote(it) }
  }
}

@Composable
private fun CodeField(code: String, change: (String) -> Unit) {
  OutlinedTextField(code, { change(it.filter(Char::isDigit).take(6)) }, singleLine = true, label = { Text(w("pair.code", "Code")) },
    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.NumberPassword), textStyle = MaterialTheme.typography.headlineSmall)
}

@Composable
private fun deviceName(platform: Platform): String = when (platform.place) {
  Place.Phone -> w("device.phone", "Phone")
  Place.Browser -> w("device.browser", "Browser")
  Place.Computer -> w("device.computer", "Computer")
}

@Composable
private fun Centered(content: @Composable () -> Unit) {
  Box(Modifier.fillMaxSize().verticalScroll(rememberScrollState()), contentAlignment = Alignment.Center) {
    Column(Modifier.widthIn(max = 440.dp).padding(24.dp), verticalArrangement = Arrangement.spacedBy(16.dp)) { content() }
  }
}
