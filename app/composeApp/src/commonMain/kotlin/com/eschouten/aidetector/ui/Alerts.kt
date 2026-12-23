package com.eschouten.aidetector.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.width
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.FilterChip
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
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.compose.foundation.layout.padding
import com.eschouten.aidetector.api.AlarmChange
import com.eschouten.aidetector.api.ApiProblem
import com.eschouten.aidetector.api.Destination
import com.eschouten.aidetector.api.Pairing
import com.eschouten.aidetector.api.PairingProgress
import com.eschouten.aidetector.api.PairingState
import com.eschouten.aidetector.api.Recipient
import com.eschouten.aidetector.api.RecipientChange
import com.eschouten.aidetector.api.addRecipient
import com.eschouten.aidetector.api.alarm
import com.eschouten.aidetector.api.alarmOutages
import com.eschouten.aidetector.api.beginTelegram
import com.eschouten.aidetector.api.cancelTelegram
import com.eschouten.aidetector.api.changeRecipient
import com.eschouten.aidetector.api.detectors
import com.eschouten.aidetector.api.pollTelegram
import com.eschouten.aidetector.api.recipients
import com.eschouten.aidetector.api.removeAlarm
import com.eschouten.aidetector.api.removeRecipient
import com.eschouten.aidetector.api.saveAlarm
import com.eschouten.aidetector.api.testAlarm
import com.eschouten.aidetector.api.testTelegram
import kotlinx.coroutines.delay
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull

@Composable
fun AlertsPage(back: () -> Unit) {
  val session = LocalSession.current
  val settings by session.settings.collectAsState()
  val recipients = rememberLoad(settings) { recipients() }
  val detectors = rememberLoad(settings) { detectors() }
  var adding by remember { mutableStateOf(false) }
  Page(w("alerts.title", "Alerts"), back) {
    Section(w("alerts.telegram", "Telegram")) {
      Text(w("alerts.telegram_text", "A message with the picture and the video, in a chat or a group."), color = MaterialTheme.colorScheme.onSurfaceVariant)
      recipients.value.orEmpty().forEach { recipient -> RecipientCard(recipient, detectors.value.orEmpty()) { recipients.reload() } }
      if (adding) TelegramPairing(detectors.value.orEmpty().map { it.id() }, { adding = false }) { adding = false; recipients.reload() }
      else OutlinedButton(onClick = { adding = true }) { Text(w("alerts.add_telegram", "Add a Telegram chat")) }
    }
    AlarmSection(detectors.value.orEmpty())
  }
}

private fun JsonObject.id() = (this["id"] as? JsonPrimitive)?.contentOrNull.orEmpty()

/** Which detectors alert it: one chip per detector. */
@Composable
fun DetectorChips(detectors: List<JsonObject>, chosen: List<String>, change: (List<String>) -> Unit) {
  FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
    detectors.forEach { detector ->
      val id = detector.id()
      FilterChip(id in chosen, { change(if (id in chosen) chosen - id else chosen + id) }, label = { Text(detector.detectorName) })
    }
  }
}

@Composable
private fun RecipientCard(recipient: Recipient, detectors: List<JsonObject>, changed: () -> Unit) {
  val attempt = rememberAttempt()
  val session = LocalSession.current
  var quiet by remember(recipient) { mutableStateOf(recipient.quiet != null) }
  var start by remember(recipient) { mutableStateOf(recipient.quiet?.get("start") ?: "22:00") }
  var end by remember(recipient) { mutableStateOf(recipient.quiet?.get("end") ?: "06:00") }
  fun save(chosen: List<String> = recipient.detectors, quietHours: Boolean = quiet) = attempt.run {
    val fields = mutableMapOf<String, kotlinx.serialization.json.JsonElement>(
      "name" to JsonPrimitive(recipient.name), "token" to JsonPrimitive(recipient.token), "chat" to JsonPrimitive(recipient.chat),
    )
    if (quietHours) fields["quiet"] = JsonObject(mapOf("start" to JsonPrimitive(start), "end" to JsonPrimitive(end)))
    session.api.changeRecipient(recipient.id, RecipientChange(JsonObject(fields), chosen, received = true))
    changed()
  }
  Card(Modifier.fillMaxWidth()) {
    Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
      Text(recipient.name, style = MaterialTheme.typography.titleSmall)
      Text(w("alerts.from", "Alerts from"), style = MaterialTheme.typography.labelMedium)
      DetectorChips(detectors, recipient.detectors) { save(it) }
      SettingSwitch(w("alerts.quiet", "Quiet hours"), w("alerts.quiet_text", "Alerts then arrive without sound."), quiet) { quiet = it; save(quietHours = it) }
      if (quiet) Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
        OutlinedTextField(start, { start = it }, Modifier.width(110.dp), singleLine = true, label = { Text(w("alerts.quiet_from", "From")) })
        OutlinedTextField(end, { end = it }, Modifier.width(110.dp), singleLine = true, label = { Text(w("alerts.quiet_until", "Until")) })
        TextButton(onClick = { save() }) { Text(w("common.save", "Save")) }
      }
      Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        OutlinedButton(onClick = { attempt.run(false) { session.api.testTelegram(recipient.token, recipient.chat) } }) { Text(w("alerts.test", "Send a test")) }
        TextButton(onClick = { attempt.run { session.api.removeRecipient(recipient.id); changed() } }) { Text(w("common.remove", "Remove")) }
      }
      ProblemNote(attempt.problem)
    }
  }
}

/** Connects a Telegram chat: a bot's token, a link to open, and a test that must arrive. */
@Composable
fun TelegramPairing(detectors: List<String>, cancel: () -> Unit, saved: () -> Unit) {
  val session = LocalSession.current
  val platform = LocalPlatform.current
  val attempt = rememberAttempt()
  var token by remember { mutableStateOf("") }
  var destination by remember { mutableStateOf(Destination.Private) }
  var pairing by remember { mutableStateOf<Pairing?>(null) }
  var state by remember { mutableStateOf<PairingState?>(null) }
  var tested by remember { mutableStateOf(false) }
  var name by remember { mutableStateOf("") }
  var problem by remember { mutableStateOf<ApiProblem?>(null) }
  DisposableEffect(Unit) {
    onDispose {
      // A link left open would hold the bot: another pairing with it is refused until it expires.
      pairing?.let { open -> session.launch { try { session.api.cancelTelegram(open.id) } catch (_: ApiProblem) {} } }
    }
  }
  LaunchedEffect(pairing) {
    val current = pairing ?: return@LaunchedEffect
    while (state?.state != PairingProgress.Matched) {
      try {
        state = session.api.pollTelegram(current.id)
        problem = null
      } catch (failure: ApiProblem) {
        problem = failure
        if (failure.code == "telegram_pairing_expired") { pairing = null; return@LaunchedEffect }
      }
      delay(2_000)
    }
    state?.chat?.let { chat -> if (name.isBlank()) name = chat.name }
  }
  Card(Modifier.fillMaxWidth()) {
    Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
      val current = pairing
      val chat = state?.chat
      when {
        current == null -> {
          Text(w("telegram.bot", "1. Make a bot: in Telegram, talk to @BotFather, send /newbot, and copy the token it gives."))
          OutlinedTextField(token, { token = it }, Modifier.fillMaxWidth(), singleLine = true, label = { Text(w("telegram.token", "The bot's token")) })
          Text(w("telegram.where", "Where should alerts go?"), style = MaterialTheme.typography.labelLarge)
          Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            FilterChip(destination == Destination.Private, { destination = Destination.Private }, label = { Text(w("telegram.private", "To me")) })
            FilterChip(destination == Destination.Group, { destination = Destination.Group }, label = { Text(w("telegram.group", "A group")) })
            FilterChip(destination == Destination.Channel, { destination = Destination.Channel }, label = { Text(w("telegram.channel", "A channel")) })
          }
          Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(onClick = { attempt.run(false) { pairing = session.api.beginTelegram(token.trim(), destination) } }, enabled = token.isNotBlank() && !attempt.busy) {
              Text(w("common.next", "Next"))
            }
            TextButton(onClick = cancel) { Text(w("common.cancel", "Cancel")) }
          }
        }
        state?.state != PairingProgress.Matched -> {
          Text(when (state?.state) {
            PairingProgress.Choosing -> when (destination) {
              Destination.Group -> w("telegram.choosing_group", "Now choose the group to add {bot} to.", "bot" to current.bot.name)
              Destination.Channel -> w("telegram.choosing_channel", "Now add {bot} to the channel as an admin.", "bot" to current.bot.name)
              Destination.Private -> w("telegram.choosing", "Almost: press Start in the chat with {bot}.", "bot" to current.bot.name)
            }
            PairingProgress.Confirming -> w("telegram.confirming", "{bot} wrote in {chat}: press the button there to confirm.", "bot" to current.bot.name, "chat" to (chat?.name ?: ""))
            else -> w("telegram.open", "2. Open the link in Telegram and press Start.")
          })
          Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
            Button(onClick = { platform.open(current.url) }) { Text(w("telegram.open_button", "Open Telegram")) }
            Busy()
          }
          Text(current.url, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
          TextButton(onClick = cancel) { Text(w("common.cancel", "Cancel")) }
        }
        chat != null -> {
          Text(w("telegram.connected", "Connected to {chat}. 3. Send a test, and see that it arrives.", "chat" to chat.name))
          Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(onClick = { attempt.run(false) { session.api.testTelegram(token.trim(), chat.id); tested = true } }) { Text(w("alerts.test", "Send a test")) }
          }
          if (tested) {
            OutlinedTextField(name, { name = it }, Modifier.fillMaxWidth(), singleLine = true, label = { Text(w("telegram.name", "Name, such as Erik's phone")) })
            Button(onClick = {
              attempt.run {
                val recipient = JsonObject(mapOf("name" to JsonPrimitive(name.trim()), "token" to JsonPrimitive(token.trim()), "chat" to JsonPrimitive(chat.id)))
                session.api.addRecipient(RecipientChange(recipient, detectors, received = true))
                pairing = null
                saved()
              }
            }, enabled = name.isNotBlank()) { Text(w("telegram.arrived", "It arrived, save")) }
          }
        }
      }
      ProblemNote(attempt.problem ?: problem)
    }
  }
}

/** The phone alarm: ntfy rings loudly, also at night. */
@Composable
fun AlarmSection(detectors: List<JsonObject>) {
  val session = LocalSession.current
  val platform = LocalPlatform.current
  val settings by session.settings.collectAsState()
  val alarm = rememberLoad(settings) { alarm() }
  val attempt = rememberAttempt()
  Section(w("alarm.title", "Phone alarm")) {
    Text(w("alarm.text", "Rings your phone loudly, also at night and when it is silent, with the free app ntfy."),
      color = MaterialTheme.colorScheme.onSurfaceVariant)
    Loaded(alarm) { known ->
      var chosen by remember(known, detectors) { mutableStateOf(if (known.saved) known.detectors else detectors.map { it.id() }) }
      Text(w("alarm.subscribe", "1. Install ntfy on the phone and open this link there."))
      Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        OutlinedButton(onClick = { platform.open(known.link) }) { Text(w("alarm.open", "Open in ntfy")) }
        OutlinedButton(onClick = { attempt.run(false) { session.api.testAlarm(known.topic) } }) { Text(w("alarm.test", "Ring it")) }
      }
      Text(known.link, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
      Text(w("alarm.detectors", "2. Which detectors ring it"), style = MaterialTheme.typography.labelLarge)
      DetectorChips(detectors, chosen) { chosen = it }
      Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Button(onClick = { attempt.run { session.api.saveAlarm(AlarmChange(known.topic, chosen)); alarm.reload() } }) { Text(w("common.save", "Save")) }
        if (known.saved) TextButton(onClick = { attempt.run { session.api.removeAlarm(); alarm.reload() } }) { Text(w("common.turn_off", "Turn off")) }
      }
      if (known.saved) SettingSwitch(w("alarm.outages", "Tell of cameras that stop"), w("alarm.outages_text", "A quiet message when a camera is no longer watched."),
        known.outages) { on -> attempt.run { session.api.alarmOutages(on); alarm.reload() } }
    }
    ProblemNote(attempt.problem)
  }
}
