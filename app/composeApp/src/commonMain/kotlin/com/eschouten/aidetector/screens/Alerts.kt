// Who hears of what is found: phones that have the app, chats on Telegram, and phones that ring.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Row
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import com.eschouten.aidetector.Editable
import com.eschouten.aidetector.LocalPages
import com.eschouten.aidetector.Route
import com.eschouten.aidetector.SettingsPage
import com.eschouten.aidetector.Unsaved
import com.eschouten.aidetector.api.Detector
import com.eschouten.aidetector.api.NewRecipient
import com.eschouten.aidetector.api.QuietHours
import com.eschouten.aidetector.api.Recipient
import com.eschouten.aidetector.api.RecipientChange
import com.eschouten.aidetector.api.Snapshot
import com.eschouten.aidetector.app.beginAlerts
import com.eschouten.aidetector.app.endAlerts
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.AskedButton
import com.eschouten.aidetector.ui.Block
import com.eschouten.aidetector.ui.Buttons
import com.eschouten.aidetector.ui.CheckLine
import com.eschouten.aidetector.ui.Field
import com.eschouten.aidetector.ui.Glyph
import com.eschouten.aidetector.ui.Group
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.Line
import com.eschouten.aidetector.ui.LocalPlatform
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.MainButton
import com.eschouten.aidetector.ui.Note
import com.eschouten.aidetector.ui.Page
import com.eschouten.aidetector.ui.Pick
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.QuietButton
import com.eschouten.aidetector.ui.Space
import com.eschouten.aidetector.ui.SwitchLine
import com.eschouten.aidetector.ui.Tone
import com.eschouten.aidetector.ui.loaded
import com.eschouten.aidetector.ui.rememberWork

/** Those that people chose, which find something to tell of. */
val Snapshot.telling: List<Detector> get() = detectors.filterNot { it.brought }

@Composable
fun AlertsPage() {
  val snapshot = LocalSession.current.snapshot
  val pages = LocalPages.current
  fun from(detectors: List<Detector>) = detectors.joinToString { it.name }.ifEmpty { t("Receives no alerts yet") }
  Page(SettingsPage.Alerts.title) {
    if (snapshot.phones.isEmpty() && snapshot.recipients.isEmpty() && snapshot.alarm == null) Note(t("Nobody gets an alert. What is found is only recorded."), Tone.Warning)
    val push = LocalPlatform.current.push
    if (push != null || snapshot.phones.isNotEmpty()) Group(t("In this app"), t("With the picture and a short clip, also away from home.")) {
      if (push != null) OnThisPhone()
      if (snapshot.phones.isNotEmpty()) {
        val detectors = snapshot.telling.filter { it.app }
        Line(snapshot.phones.joinToString(), from(detectors), Icons.Phone, onClick = { pages.go(Route.Edit(Editable.Phones)) })
      }
    }
    Group("Telegram", t("A message with the clip, and buttons to say whether it is correct.")) {
      snapshot.recipients.forEach { recipient ->
        val detectors = snapshot.telling.filter { recipient.id in it.recipients }
        Line(recipient.name, from(detectors), Icons.Telegram, onClick = { pages.go(Route.Edit(Editable.Chat, recipient.id)) })
      }
      Line(t("Connect a phone, group or channel"), icon = Icons.Add, onClick = { pages.go(Route.Edit(Editable.Chat)) })
    }
    Group(t("Phone alarm"), t("Rings loudly, also at night and when the phone is on silent.")) {
      val edit = { pages.go(Route.Edit(Editable.Alarm)) }
      if (snapshot.alarm == null) Line(t("Set up a phone alarm"), icon = Icons.Add, onClick = edit)
      else Line(t("The ntfy app"), from(snapshot.telling.filter { it.alarm }), Icons.Alarm, onClick = edit)
    }
  }
}

// ---- phones that have the app -----------------------------------------------------------

/** Whether this phone takes alerts. */
@Composable
private fun OnThisPhone() {
  val session = LocalSession.current
  val platform = LocalPlatform.current
  val work = rememberWork()
  val here = loaded("phone alerts", session.snapshot.phones) { session.api.phoneAlerts() }
  SwitchLine(
    t("On this phone"), here.value?.on == true,
    { on -> work.start { if (on) platform.beginAlerts(session) else platform.endAlerts(session) } },
    enabled = here.value != null && !work.busy,
  )
  if (work.problem != null) Block { ProblemNote(work.problem) }
}

@Composable
fun PhonesEditor() {
  val session = LocalSession.current
  val pages = LocalPages.current
  val work = rememberWork()
  val opened = remember { session.snapshot.telling.filter { it.app }.mapTo(mutableSetOf()) { it.id }.toSet() }
  var alerting by remember { mutableStateOf(opened) }
  Unsaved(alerting != opened)
  Page(t("In this app")) {
    DetectorChoice(alerting) { alerting = it }
    ProblemNote(work.problem)
    Buttons {
      MainButton(
        t("Save"),
        {
          work.start {
            session.take(session.api.alertPhones(alerting.toList()))
            pages.done()
          }
        },
        busy = work.busy,
        enabled = alerting != opened,
      )
    }
  }
}

/** The detectors that tell somebody. */
@Composable
fun DetectorChoice(chosen: Set<String>, onChange: (Set<String>) -> Unit) {
  val detectors = LocalSession.current.snapshot.telling
  if (detectors.isNotEmpty()) Group(t("Alerts about")) {
    detectors.forEach { detector ->
      CheckLine(detector.name, detector.id in chosen, { on -> onChange(if (on) chosen + detector.id else chosen - detector.id) })
    }
  }
}

// ---- a chat -----------------------------------------------------------------------------

/** Connects a chat and saves it at once, for a page that is about something else. These detectors
 *  alert it; none says so itself with null. */
@Composable
fun NewChat(alertedBy: List<String>?, onSaved: (String) -> Unit) {
  val session = LocalSession.current
  val work = rememberWork()
  ProblemNote(work.problem)
  Pairing { chat ->
    work.start {
      val known = session.snapshot.recipients.find { it.token == chat.token && it.chat == chat.id }
      if (known != null) onSaved(known.id)
      else {
        val name = free(chat.name.ifBlank { chat.id }, session.snapshot.recipients.map { it.name })
        val changed = session.api.save(RecipientChange(NewRecipient(name, chat.token, chat.id), alertedBy, received = true), null)
        session.take(changed)
        onSaved(changed.id!!)
      }
    }
  }
}

@Composable
fun ChatEditor(id: String?) {
  val snapshot = LocalSession.current.snapshot
  val pages = LocalPages.current
  val recipient = snapshot.recipients.find { it.id == id }
  val first = remember { snapshot.recipients.isEmpty() }
  when {
    recipient != null -> ChatForm(recipient)
    id != null -> GonePage(t("This chat no longer exists."))
    // It gets every alert at any hour, as there is nothing to divide yet.
    first -> Page(t("Connect Telegram")) { NewChat(snapshot.telling.map { it.id }) { pages.done() } }
    else -> ChatForm(null)
  }
}

@Composable
private fun ChatForm(recipient: Recipient?) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val detectors = session.snapshot.telling
  val work = rememberWork()
  val opened = remember { detectors.filter { recipient == null || recipient.id in it.recipients }.mapTo(mutableSetOf()) { it.id }.toSet() }
  var name by remember { mutableStateOf(recipient?.name.orEmpty()) }
  var quiet by remember { mutableStateOf(recipient?.quiet) }
  var alertedBy by remember { mutableStateOf(opened) }
  // The chat that it is now, or that was just connected.
  var chat by remember { mutableStateOf(recipient?.let { PairedWith(it.token, it.chat, it.name) }) }
  var connecting by remember { mutableStateOf(recipient == null) }
  val connected = chat?.takeIf { it.token != recipient?.token || it.id != recipient.chat }
  val changed = connected != null || (recipient != null && (name != recipient.name || quiet != recipient.quiet || alertedBy != opened))
  Unsaved(changed)
  Page(recipient?.name ?: t("Connect Telegram")) {
    val now = chat
    if (connecting || now == null) {
      Pairing {
        chat = it
        connecting = false
        if (name.isBlank()) name = it.name
      }
      return@Page
    }
    if (connected != null) Note(t("{chat} is connected.", "chat" to connected.name), Tone.Good)
    Field(t("Name"), name, { name = it.take(80) })
    DetectorChoice(alertedBy) { alertedBy = it }
    QuietChoice(quiet) { quiet = it }
    if (recipient != null && connected == null) Group(t("Connection")) {
      val testing = rememberWork()
      var sent by remember { mutableStateOf(false) }
      Line(t("Send a test message"), if (sent) t("It is sent.") else null, Icons.Telegram) {
        QuietButton(t("Send"), {
          testing.start {
            session.api.testTelegram(now.token, now.id)
            sent = true
          }
        }, busy = testing.busy)
      }
      if (testing.problem != null) Block { ProblemNote(testing.problem) }
      Line(t("Connect it again"), t("For another bot, or another chat"), Icons.Link, onClick = { connecting = true }) { Glyph(Icons.Next) }
    }
    ProblemNote(work.problem)
    Buttons {
      MainButton(
        t("Save"),
        {
          work.start {
            val change = RecipientChange(NewRecipient(name.trim(), now.token, now.id, quiet), alertedBy.toList(), received = connected != null)
            session.take(session.api.save(change, recipient?.id))
            pages.done()
          }
        },
        busy = work.busy,
        enabled = changed && name.isNotBlank(),
      )
      if (recipient != null) AskedButton(
        t("Remove this chat"),
        t("Remove {name}?", "name" to recipient.name),
        t("It no longer receives alerts."),
        t("Remove"),
        work,
      ) {
        session.take(session.api.removeRecipient(recipient.id))
        pages.done()
      }
    }
  }
}

/** Every half hour of a day. */
private val times = List(48) { "${(it / 2).toString().padStart(2, '0')}:${if (it % 2 == 0) "00" else "30"}" }

@Composable
private fun QuietChoice(quiet: QuietHours?, onChange: (QuietHours?) -> Unit) = Group(t("Quiet hours")) {
  SwitchLine(
    t("Without sound for part of the day"), quiet != null, { onChange(if (it) QuietHours("22:00", "06:00") else null) },
    t("Messages still arrive. The phone alarm keeps ringing."),
  )
  if (quiet != null) Block {
    Row(horizontalArrangement = Arrangement.spacedBy(Space.m)) {
      // Another time than on the half hour may stand in the settings.
      fun options(chosen: String) = (times + chosen).distinct().sorted().map { it to it }
      Pick(t("From"), options(quiet.start), quiet.start, { onChange(quiet.copy(start = it)) }, icon = Icons.Time)
      Pick(t("Until"), options(quiet.end), quiet.end, { onChange(quiet.copy(end = it)) }, icon = Icons.Time)
    }
  }
}
