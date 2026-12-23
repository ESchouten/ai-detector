package com.eschouten.aidetector.ui

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.KeyboardArrowRight
import androidx.compose.material.icons.filled.Archive
import androidx.compose.material.icons.filled.Code
import androidx.compose.material.icons.filled.Computer
import androidx.compose.material.icons.filled.Devices
import androidx.compose.material.icons.filled.Favorite
import androidx.compose.material.icons.filled.Hub
import androidx.compose.material.icons.filled.Language
import androidx.compose.material.icons.filled.NotificationsActive
import androidx.compose.material.icons.filled.Pets
import androidx.compose.material.icons.filled.Psychology
import androidx.compose.material.icons.filled.Storage
import androidx.compose.material.icons.automirrored.filled.Subject
import androidx.compose.material.icons.filled.Timeline
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material.icons.filled.Videocam
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.ListItem
import androidx.compose.material3.ListItemDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.api.ApiJson
import com.eschouten.aidetector.api.ApiProblem
import com.eschouten.aidetector.api.Heartbeat
import com.eschouten.aidetector.api.PairingCode
import com.eschouten.aidetector.api.backup
import com.eschouten.aidetector.api.clearModels
import com.eschouten.aidetector.api.detectorLog
import com.eschouten.aidetector.api.devices
import com.eschouten.aidetector.api.diagnostics
import com.eschouten.aidetector.api.forgetDevice
import com.eschouten.aidetector.api.heartbeat
import com.eschouten.aidetector.api.identityStorage
import com.eschouten.aidetector.api.kinds
import com.eschouten.aidetector.api.newPairingCode
import com.eschouten.aidetector.api.recordingsBefore
import com.eschouten.aidetector.api.recover
import com.eschouten.aidetector.api.recovery
import com.eschouten.aidetector.api.removeRecordingsBefore
import com.eschouten.aidetector.api.replaceSettings
import com.eschouten.aidetector.api.restore
import com.eschouten.aidetector.api.setHeartbeat
import com.eschouten.aidetector.api.setLanguage
import com.eschouten.aidetector.api.settings
import com.eschouten.aidetector.api.space
import kotlinx.coroutines.launch
import kotlinx.datetime.DatePeriod
import kotlinx.datetime.TimeZone
import kotlinx.datetime.minus
import kotlinx.datetime.todayIn
import kotlinx.serialization.json.JsonObject
import kotlin.time.Clock

/** Everything that can be set, in the order a person sets it up. */
@Composable
fun SettingsScreen() {
  val navigator = LocalNavigator.current
  val session = LocalSession.current
  val cameras by session.cameras.collectAsState()
  val access by session.access.collectAsState()
  val kinds = rememberLoad { kinds() }
  Page(w("settings.title", "Settings")) {
    Section {
      Item(Icons.Default.Videocam, w("settings.cameras", "Cameras"), w.count("settings.cameras_count", cameras.size, "{n} camera", "{n} cameras")) { navigator.open(Route.Cameras) }
      Item(Icons.Default.Tune, w("settings.detectors", "Detectors"), w("settings.detectors_text", "What is looked for, on which cameras")) { navigator.open(Route.Detectors) }
      Item(Icons.Default.NotificationsActive, w("settings.alerts", "Alerts"), w("settings.alerts_text", "Telegram and the phone alarm")) { navigator.open(Route.Alerts) }
      Item(Icons.Default.Psychology, w("settings.connections", "AI check"), w("settings.connections_text", "An AI that looks again before an alert goes")) { navigator.open(Route.Connections) }
      if (kinds.value.orEmpty().isNotEmpty()) Item(Icons.Default.Pets, w("settings.recognition", "Recognising"), w("settings.recognition_text", "Knowing each one by its coat")) { navigator.open(Route.Recognition) }
      Item(Icons.Default.Hub, w("settings.agrigate", "Agrigate"), w("settings.agrigate_text", "Names from the milking robots")) { navigator.open(Route.Agrigate) }
    }
    Section {
      Item(Icons.Default.Timeline, w("settings.history", "Camera history"), w("settings.history_text", "When each camera was watched")) { navigator.open(Route.History) }
      Item(Icons.Default.Storage, w("settings.storage", "Storage"), w("settings.storage_text", "Space, and removing old recordings")) { navigator.open(Route.Storage) }
      Item(Icons.Default.Archive, w("settings.backup", "Backup"), w("settings.backup_text", "Save or restore all settings")) { navigator.open(Route.Backup) }
      Item(Icons.Default.Devices, w("settings.devices", "Phones and computers"), w("settings.devices_text", "Pair a phone to use the app there")) { navigator.open(Route.Devices) }
      LocalPlatform.current.computer?.let {
        Item(Icons.Default.Computer, w("settings.computer", "This computer"), w("settings.computer_text", "Opening at sign-in, and updates")) { navigator.open(Route.Computer) }
      }
      Item(Icons.Default.Language, w("settings.language", "Language"), LANGUAGE_NAMES[session.language] ?: w("settings.language_device", "As this device")) { navigator.open(Route.Language) }
    }
    Section {
      Item(Icons.AutoMirrored.Filled.Subject, w("settings.logs", "Logs and diagnostics"), w("settings.logs_text", "What the detector wrote, to send for help")) { navigator.open(Route.Logs) }
      Item(Icons.Default.Favorite, w("settings.heartbeat", "Heartbeat"), w("settings.heartbeat_text", "Tell an outside monitor the detector is alive")) { navigator.open(Route.Heartbeat) }
      Item(Icons.Default.Code, w("settings.advanced", "All settings as text"), w("settings.advanced_text", "For what the pages do not offer")) { navigator.open(Route.Advanced) }
    }
    access?.let { Text(w("settings.version", "AI Detector {version}", "version" to it.version), color = MaterialTheme.colorScheme.onSurfaceVariant,
      style = MaterialTheme.typography.bodySmall) }
  }
}

@Composable
fun Item(icon: ImageVector?, title: String, text: String? = null, open: () -> Unit) {
  ListItem(
    headlineContent = { Text(title) },
    supportingContent = text?.let { { Text(it) } },
    leadingContent = icon?.let { { Icon(it, null) } },
    trailingContent = { Icon(Icons.AutoMirrored.Filled.KeyboardArrowRight, null) },
    modifier = Modifier.clickable(onClick = open),
    colors = ListItemDefaults.colors(containerColor = Color.Transparent),
  )
}

@Composable
fun LanguagePage(back: () -> Unit) {
  val session = LocalSession.current
  val attempt = rememberAttempt()
  val platform = LocalPlatform.current
  Page(w("language.title", "Language"), back) {
    Section {
      Text(w("language.text", "For the app on every device, and for the alerts."), color = MaterialTheme.colorScheme.onSurfaceVariant)
      LANGUAGES.forEach { language ->
        Row(Modifier.fillMaxWidth().clickable { attempt.run { session.api.setLanguage(language) } },
          verticalAlignment = Alignment.CenterVertically) {
          RadioButton(session.language == language || (session.language == null && languageOf(platform.deviceLanguage) == language),
            { attempt.run { session.api.setLanguage(language) } })
          Text(LANGUAGE_NAMES.getValue(language))
        }
      }
      ProblemNote(attempt.problem)
    }
  }
}

@Composable
fun HeartbeatPage(back: () -> Unit) {
  val loaded = rememberLoad { heartbeat() }
  val attempt = rememberAttempt()
  val session = LocalSession.current
  Page(w("heartbeat.title", "Heartbeat"), back) {
    Loaded(loaded) { saved ->
      var url by remember { mutableStateOf(saved?.url.orEmpty()) }
      var interval by remember { mutableStateOf((saved?.interval ?: 60.0).toInt().toString()) }
      Section {
        Text(w("heartbeat.text", "The detector calls this address while it watches, so a monitor such as Uptime Kuma or Healthchecks can tell you when it stops."),
          color = MaterialTheme.colorScheme.onSurfaceVariant)
        OutlinedTextField(url, { url = it }, Modifier.fillMaxWidth(), label = { Text(w("heartbeat.url", "Address")) }, singleLine = true)
        OutlinedTextField(interval, { interval = it.filter(Char::isDigit) }, label = { Text(w("heartbeat.interval", "Every so many seconds")) }, singleLine = true)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
          Button(onClick = { attempt.run { session.api.setHeartbeat(Heartbeat(url.trim(), interval.toDoubleOrNull() ?: 60.0)); loaded.reload() } },
            enabled = url.isNotBlank()) { Text(w("common.save", "Save")) }
          if (saved != null) OutlinedButton(onClick = { attempt.run { session.api.setHeartbeat(null); url = ""; loaded.reload() } }) {
            Text(w("common.turn_off", "Turn off"))
          }
        }
        ProblemNote(attempt.problem)
      }
    }
  }
}

/** All settings as JSON, for what no page offers; saved only if nobody changed them meanwhile. */
@Composable
fun AdvancedPage(back: () -> Unit) {
  val loaded = rememberLoad { settings() }
  val attempt = rememberAttempt()
  val session = LocalSession.current
  val pretty = remember { kotlinx.serialization.json.Json { prettyPrint = true } }
  Page(w("advanced.title", "All settings as text"), back) {
    Loaded(loaded) { opened ->
      var text by remember(opened) { mutableStateOf(pretty.encodeToString(JsonObject.serializer(), opened)) }
      var invalid by remember { mutableStateOf(false) }
      Note(w("advanced.warning", "A mistake here can stop the detector. A backup first is wise."), warning = true)
      OutlinedTextField(text, { text = it; invalid = false }, Modifier.fillMaxWidth().heightIn(min = 400.dp),
        textStyle = MaterialTheme.typography.bodySmall.copy(fontFamily = FontFamily.Monospace), isError = invalid)
      if (invalid) Note(w("advanced.invalid", "This is not valid JSON."), warning = true)
      Button(onClick = {
        val parsed = runCatching { ApiJson.parseToJsonElement(text) as JsonObject }.getOrNull()
        if (parsed == null) invalid = true
        else attempt.run { session.api.replaceSettings(parsed, opened); loaded.reload() }
      }) { Text(w("common.save", "Save")) }
      ProblemNote(attempt.problem)
    }
  }
}

@Composable
fun LogsPage(back: () -> Unit) {
  val log = rememberLoad { detectorLog() }
  val platform = LocalPlatform.current
  val session = LocalSession.current
  val scope = rememberCoroutineScope()
  Page(w("logs.title", "Logs and diagnostics"), back) {
    Section(w("logs.diagnostics", "Diagnostics")) {
      Text(w("logs.diagnostics_text", "One file with the logs and settings, without passwords, keys or tokens, to send to whoever helps you."),
        color = MaterialTheme.colorScheme.onSurfaceVariant)
      Button(onClick = { scope.launch { platform.download(session.api, session.api.diagnostics(), "ai-detector-diagnostics.zip") } }) {
        Text(w("logs.download", "Download diagnostics"))
      }
    }
    Section(w("logs.detector", "What the detector wrote last")) {
      Loaded(log) { text ->
        SelectionContainer {
          Text(text.takeLast(30_000).ifBlank { w("logs.empty", "Nothing yet.") }, style = MaterialTheme.typography.bodySmall.copy(fontFamily = FontFamily.Monospace))
        }
      }
      TextButton(onClick = { log.reload() }) { Text(w("common.refresh", "Read again")) }
    }
  }
}

@Composable
fun DevicesPage(back: () -> Unit) {
  val devices = rememberLoad { devices() }
  val attempt = rememberAttempt()
  val session = LocalSession.current
  var code by remember { mutableStateOf<PairingCode?>(null) }
  Page(w("devices.title", "Phones and computers"), back) {
    Section(w("devices.pair", "Pair a phone or another computer")) {
      Text(w("devices.pair_text", "Install AI Detector on the phone, or open this detector's address in a browser elsewhere, and type the code there."),
        color = MaterialTheme.colorScheme.onSurfaceVariant)
      code?.let { shown ->
        Text(shown.code.chunked(3).joinToString(" "), style = MaterialTheme.typography.displaySmall)
        Text(w("devices.address", "Address"), style = MaterialTheme.typography.labelLarge)
        SelectionContainer { Column { shown.addresses.forEach { Text(it, style = MaterialTheme.typography.titleMedium) } } }
        Text(w("devices.address_text", "The name works on most networks; otherwise one of the numbers."), style = MaterialTheme.typography.bodySmall,
          color = MaterialTheme.colorScheme.onSurfaceVariant)
      }
      Button(onClick = { attempt.run(false) { code = session.api.newPairingCode() } }) {
        Text(if (code == null) w("devices.code", "Show a code") else w("devices.new_code", "Another code"))
      }
      if (code != null) Text(w("devices.code_valid", "The code works for five minutes, once."), style = MaterialTheme.typography.bodySmall)
      ProblemNote(attempt.problem)
    }
    Section(w("devices.paired", "Paired")) {
      Loaded(devices) { all ->
        if (all.isEmpty()) Text(w("devices.none", "None yet. This computer needs no pairing."))
        all.forEach { device ->
          Row(verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
              Text(device.name + if (device.current) " · " + w("devices.this", "this one") else "")
              Text(w("devices.since", "Paired {when}", "when" to moment(kotlin.time.Instant.fromEpochMilliseconds((device.created * 1000).toLong()).toString())),
                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            TextButton(onClick = { attempt.run(false) { session.api.forgetDevice(device.id); devices.reload() } }) { Text(w("devices.forget", "Forget")) }
          }
        }
      }
    }
  }
}

@Composable
fun StoragePage(back: () -> Unit) {
  val space = rememberLoad { space() }
  val identities = rememberLoad { identityStorage() }
  val attempt = rememberAttempt()
  val session = LocalSession.current
  val today = Clock.System.todayIn(TimeZone.currentSystemDefault())
  var months by remember { mutableStateOf(3) }
  val day = today.minus(DatePeriod(months = months)).toString()
  val before = rememberLoad(day) { recordingsBefore(day) }
  var clearing by remember { mutableStateOf(false) }
  Page(w("storage.title", "Storage"), back) {
    Loaded(space) { free ->
      Section(w("storage.space", "Space")) {
        androidx.compose.material3.LinearProgressIndicator({ 1f - free.available.toFloat() / free.total.coerceAtLeast(1) }, Modifier.fillMaxWidth())
        Text(w("storage.free", "{free} free of {total}", "free" to bytes(free.available), "total" to bytes(free.total)))
        if (free.low) Note(w("storage.low", "Space is running out. Recordings stop when it is gone."), warning = true)
      }
    }
    Section(w("storage.old", "Old recordings")) {
      FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        listOf(1, 3, 6, 12).forEach { m ->
          androidx.compose.material3.FilterChip(months == m, { months = m },
            label = { Text(w.count("storage.months", m, "Older than {n} month", "Older than {n} months")) })
        }
      }
      before.value?.let { found ->
        Text(w.count("storage.count", found.count, "{n} recording", "{n} recordings"))
        Button(onClick = { attempt.run(false) { session.api.removeRecordingsBefore(day, found.revision); before.reload(); space.reload() } },
          enabled = found.count > 0) { Text(w("storage.remove", "Remove them")) }
      }
    }
    identities.value?.let { stored ->
      Section(w("storage.identities", "Identities")) {
        Text(w("storage.identities_text", "{size} for {named} sightings with a name and {other} without",
          "size" to bytes(stored.bytes), "named" to stored.named, "other" to stored.other))
      }
    }
    Section(w("storage.models", "Prepared models")) {
      Text(w("storage.models_text", "Models made ready for this computer's chip. They are made again when needed, which takes a while."),
        color = MaterialTheme.colorScheme.onSurfaceVariant)
      OutlinedButton(onClick = { clearing = true }) { Text(w("storage.clear", "Remove them")) }
    }
    ProblemNote(attempt.problem ?: space.problem)
  }
  if (clearing) AlertDialog(
    onDismissRequest = { clearing = false },
    title = { Text(w("storage.clear_title", "Remove the prepared models?")) },
    text = { Text(w("storage.clear_text", "Monitoring stops while they are made again.")) },
    confirmButton = { Button(onClick = { attempt.run { session.api.clearModels(); clearing = false; space.reload() } }) { Text(w("storage.clear", "Remove them")) } },
    dismissButton = { TextButton(onClick = { clearing = false }) { Text(w("common.cancel", "Cancel")) } },
  )
}

@Composable
fun BackupPage(back: () -> Unit) {
  val platform = LocalPlatform.current
  val session = LocalSession.current
  val scope = rememberCoroutineScope()
  val recovery = rememberLoad { recovery() }
  val attempt = rememberAttempt()
  var restored by remember { mutableStateOf(false) }
  Page(w("backup.title", "Backup"), back) {
    Section(w("backup.save", "Save a backup")) {
      Text(w("backup.save_text", "All settings in one file: cameras, detectors, alerts and names. Recordings are not in it."),
        color = MaterialTheme.colorScheme.onSurfaceVariant)
      Button(onClick = { scope.launch { platform.download(session.api, session.api.backup(), "ai-detector-backup.zip") } }) {
        Text(w("backup.download", "Download backup"))
      }
    }
    Section(w("backup.restore", "Restore a backup")) {
      RestoreBackup { restored = true }
      if (restored) Note(w("backup.restored", "The backup was restored."))
    }
    if (recovery.value?.available == true) Section(w("backup.recover", "Go back to the last settings that worked")) {
      OutlinedButton(onClick = { attempt.run { session.api.recover(); recovery.reload() } }) { Text(w("backup.recover_button", "Go back")) }
      ProblemNote(attempt.problem)
    }
  }
}

/** Picks a backup (this version's, 1.0's, or a bare config.json) and restores it. */
@Composable
fun RestoreBackup(done: () -> Unit) {
  val platform = LocalPlatform.current
  val session = LocalSession.current
  val attempt = rememberAttempt()
  Text(w("backup.restore_text", "Takes the place of all settings here. A backup of version 1.0 works too."),
    color = MaterialTheme.colorScheme.onSurfaceVariant)
  OutlinedButton(onClick = {
    attempt.run {
      val picked = platform.pickFile() ?: return@run
      session.api.restore(picked.name, picked.bytes)
      done()
    }
  }, enabled = !attempt.busy) { Text(w("backup.pick", "Choose a backup…")) }
  ProblemNote(attempt.problem)
}

/** When the saved settings cannot be read: go back to the last that worked, or restore a backup. */
@Composable
fun RecoveryScreen(problem: ApiProblem) {
  val session = LocalSession.current
  val recovery = rememberLoad { recovery() }
  val attempt = rememberAttempt()
  Page(w("recovery.title", "The settings cannot be read")) {
    Note(problemText(problem), warning = true)
    if (recovery.value?.available == true) Section(w("recovery.last", "Go back to the last settings that worked")) {
      Button(onClick = { attempt.run { session.api.recover() } }) { Text(w("backup.recover_button", "Go back")) }
      ProblemNote(attempt.problem)
    }
    Section(w("backup.restore", "Restore a backup")) { RestoreBackup {} }
    HorizontalDivider()
    Text(w("recovery.advanced", "Or mend them by hand in Settings, All settings as text, once they can be read."),
      color = MaterialTheme.colorScheme.onSurfaceVariant)
  }
}

@Composable
fun SettingSwitch(title: String, text: String?, checked: Boolean, change: (Boolean) -> Unit) {
  Row(Modifier.fillMaxWidth().clickable { change(!checked) }.padding(vertical = 4.dp), verticalAlignment = Alignment.CenterVertically) {
    Column(Modifier.weight(1f)) {
      Text(title)
      text?.let { Text(it, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant) }
    }
    Switch(checked, change)
  }
}
