// The AI services that look at a recording before anybody hears of it.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.Editable
import com.eschouten.aidetector.LocalPages
import com.eschouten.aidetector.Route
import com.eschouten.aidetector.SettingsPage
import com.eschouten.aidetector.Unsaved
import com.eschouten.aidetector.api.Connection
import com.eschouten.aidetector.api.NewConnection
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.AskedButton
import com.eschouten.aidetector.ui.Buttons
import com.eschouten.aidetector.ui.Empty
import com.eschouten.aidetector.ui.Field
import com.eschouten.aidetector.ui.Glyph
import com.eschouten.aidetector.ui.Group
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.Line
import com.eschouten.aidetector.ui.LocalPlatform
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.MainButton
import com.eschouten.aidetector.ui.OneOf
import com.eschouten.aidetector.ui.Page
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.SideButton
import com.eschouten.aidetector.ui.Space
import com.eschouten.aidetector.ui.Step
import com.eschouten.aidetector.ui.rememberWork

private const val GOOGLE = "gemini/"

val Connection.title: String get() = name ?: model.first()

@Composable
fun AiPage() {
  val snapshot = LocalSession.current.snapshot
  val pages = LocalPages.current
  val add = { pages.go(Route.Edit(Editable.Ai)) }
  Page(SettingsPage.Ai.title) {
    if (snapshot.connections.isEmpty()) Empty(
      Icons.Ai, t("Fewer false alarms"),
      t("An AI can look at every recording first. Nobody gets an alert when nothing is going on."),
    ) { MainButton(t("Connect an AI service"), add, icon = Icons.Add) }
    else Group(null, t("They look at a recording before anybody gets an alert. You choose under What to look for whether they are asked.")) {
      snapshot.connections.forEach { connection ->
        val asked = snapshot.detectors.filter { it.connection == connection.id }.joinToString { it.name }
        Line(connection.title, asked.ifEmpty { t("Not used yet") }, Icons.Ai, onClick = { pages.go(Route.Edit(Editable.Ai, connection.id)) })
      }
      Line(t("Connect an AI service"), icon = Icons.Add, onClick = add)
    }
  }
}

@Composable
fun AiEditor(id: String?) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val connection = session.snapshot.connections.find { it.id == id }
  if (id != null && connection == null) GonePage(t("This AI service no longer exists."))
  else Page(connection?.title ?: t("Connect an AI service")) { AiForm(connection) { pages.done() } }
}

/** Fills in a service, and tries it before it is saved. */
@Composable
fun AiForm(connection: Connection?, onSaved: (String) -> Unit) {
  val session = LocalSession.current
  val platform = LocalPlatform.current
  val work = rememberWork()
  val taken = session.snapshot.connections.filter { it.id != connection?.id }.map { it.title }
  var google by remember { mutableStateOf(connection == null || (connection.url == null && connection.model.all { it.startsWith(GOOGLE) })) }
  var name by remember { mutableStateOf(connection?.title.orEmpty()) }
  var models by remember { mutableStateOf(connection?.model?.joinToString().orEmpty()) }
  var key by remember { mutableStateOf(connection?.key.orEmpty()) }
  var address by remember { mutableStateOf(connection?.url.orEmpty()) }

  val asked = models.split(',').map(String::trim).filter(String::isNotEmpty)
  val filled = NewConnection(
    name = name.trim().ifEmpty {
      val first = if (google) "Google Gemini" else asked.firstOrNull().orEmpty()
      generateSequence(2) { it + 1 }.map { "$first $it" }.let { sequenceOf(first) + it }.first { it !in taken }
    },
    model = if (google && connection == null) session.snapshot.googleModels else asked,
    key = key.trim().ifEmpty { null },
    url = address.trim().ifEmpty { null }.takeUnless { google },
    headers = connection?.headers.orEmpty(),
  )
  val ready = if (google) filled.key != null else filled.model.isNotEmpty()
  Unsaved(connection?.let { NewConnection(it.title, it.model, it.key, it.url, it.headers) != filled } ?: (key.isNotEmpty() || models.isNotEmpty()))
  val save = {
    work.start {
      session.api.test(filled)
      val changed = session.api.save(filled, connection?.id)
      session.take(changed)
      onSaved(changed.id!!)
    }
  }

  if (connection == null) OneOf(listOf(true to "Google Gemini", false to t("Another service")), google, { google = it })
  if (google) {
    Step(1, t("Open Google AI Studio and sign in with a Google account")) {
      Quiet(t("The first time, accept the terms."))
      SideButton(t("Open Google AI Studio"), { platform.open("https://aistudio.google.com/apikey") }, icon = Icons.Link)
    }
    Step(2, t("Choose the copy icon to the right of your key")) {
      KeyAtGoogle()
      Quiet(t("No key in the list yet? First choose {create}, then {confirm}.", "create" to "Create API key", "confirm" to "Create key"))
    }
    Step(3, t("Paste the key")) {
      Field(t("Key"), key, { key = it }, secret = true, onDone = { if (ready) save() })
    }
  } else {
    Field(
      t("Model"), models, { models = it }, example = "openai/gpt-5-mini", keyboard = KeyboardType.Uri,
      help = t("The service, and what it calls the model. Separate several with commas: the next one is asked when one does not answer."),
    )
    Field(t("Key"), key, { key = it }, secret = true)
    Field(
      t("Address"), address, { address = it }, example = "http://192.168.1.10:11434/v1", keyboard = KeyboardType.Uri,
      help = t("Only for a service of your own with the same API as OpenAI."),
    )
  }
  if (connection != null) Field(t("Name"), name, { name = it.take(80) })
  if (work.busy) Quiet(t("It is asked about a picture, which can take a minute."))
  ProblemNote(work.problem)
  Buttons {
    MainButton(t("Try it and save"), save, busy = work.busy, enabled = ready)
    if (connection != null) AskedButton(
      t("Remove this service"),
      t("Remove {name}?", "name" to connection.title),
      t("From then on these alerts are sent at once, without a check."),
      t("Remove"),
      work,
    ) {
      session.take(session.api.removeConnection(connection.id))
      onSaved(connection.id)
    }
  }
}

/** A key as Google shows it, which is in English in every language, with a ring around what to choose. */
@Composable
private fun KeyAtGoogle() = Row(
  Modifier.clearAndSetSemantics {}.widthIn(max = 320.dp).fillMaxWidth()
    .border(1.dp, MaterialTheme.colorScheme.outlineVariant, MaterialTheme.shapes.medium).padding(horizontal = Space.l, vertical = Space.m),
  verticalAlignment = Alignment.CenterVertically,
) {
  Column(Modifier.weight(1f)) {
    Text("…a1B2", style = MaterialTheme.typography.labelLarge)
    Text("Default Gemini API Key", color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall)
  }
  Box(Modifier.border(2.dp, MaterialTheme.colorScheme.primary, CircleShape).padding(Space.s)) { Glyph(Icons.Copy) }
}
