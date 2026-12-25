// What stands behind the app: what the detector says, and all settings as they are saved.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.text.input.TextFieldState
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.TextRange
import androidx.compose.ui.text.input.KeyboardType
import com.eschouten.aidetector.SettingsPage
import com.eschouten.aidetector.Unsaved
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.Buttons
import com.eschouten.aidetector.ui.Field
import com.eschouten.aidetector.ui.IconAction
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.LocalPlatform
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.MainButton
import com.eschouten.aidetector.ui.Note
import com.eschouten.aidetector.ui.PageFrame
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.QuietButton
import com.eschouten.aidetector.ui.Show
import com.eschouten.aidetector.ui.SideButton
import com.eschouten.aidetector.ui.Space
import com.eschouten.aidetector.ui.Tone
import com.eschouten.aidetector.ui.even
import com.eschouten.aidetector.ui.loaded
import com.eschouten.aidetector.ui.pagePadding
import com.eschouten.aidetector.ui.rememberWork
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonObject

@Composable
fun LogPage() {
  val session = LocalSession.current
  val (api, platform) = session.api to LocalPlatform.current
  val log = loaded("log", session.status.state) { api.log() }
  val saving = rememberWork()
  var sought by remember { mutableStateOf("") }
  PageFrame(SettingsPage.Log.title, actions = {
    IconAction(Icons.Refresh, t("Refresh"), log::reload)
    IconAction(Icons.Copy, t("Copy"), { log.value?.let(platform::copy) })
  }) {
    Column(Modifier.fillMaxSize().padding(pagePadding()), Arrangement.spacedBy(Space.m)) {
      Quiet(t("For somebody who helps you: the diagnostics hold this log and the settings, without passwords and keys."))
      ProblemNote(saving.problem)
      SideButton(t("Save the diagnostics"), {
        saving.start { platform.save(api, api.diagnostics, "ai-detector-diagnostics.zip") }
      }, icon = Icons.Save, busy = saving.busy)
      Field(t("Find in the log"), sought, { sought = it })
      log.Show(Modifier) { text ->
        val lines = remember(text, sought) { text.lines().filter { it.isNotBlank() && it.contains(sought.trim(), ignoreCase = true) } }
        val list = rememberLazyListState()
        // The newest is what one looks for.
        LaunchedEffect(lines) { if (lines.isNotEmpty()) list.scrollToItem(lines.lastIndex) }
        if (lines.isEmpty()) Quiet(if (sought.isBlank()) t("The log fills once watching starts.") else t("Nothing in the log matches."))
        SelectionContainer {
          LazyColumn(Modifier.fillMaxSize(), list, verticalArrangement = Arrangement.spacedBy(Space.xs)) {
            items(lines) { Text(it, style = MaterialTheme.typography.bodySmall.even) }
          }
        }
      }
    }
  }
}

private val shown = Json { prettyPrint = true }

@Composable
fun TextPage() {
  val session = LocalSession.current
  val api = session.api
  val opened = loaded("settings", once = true) { api.settings() }
  PageFrame(SettingsPage.Text.title) {
    opened.Show(Modifier.padding(pagePadding())) { settings -> SettingsText(settings) { opened.reload() } }
  }
}

@Composable
private fun SettingsText(opened: JsonObject, onReload: () -> Unit) {
  val session = LocalSession.current
  val before = remember(opened) { shown.encodeToString(opened) }
  val field = remember(opened) { TextFieldState(before, TextRange.Zero) }
  val changed by remember(opened) { derivedStateOf { !field.text.contentEquals(before) } }
  var wrong by remember(opened) { mutableStateOf<String?>(null) }
  val work = rememberWork()
  Unsaved(changed)
  Column(Modifier.fillMaxSize().padding(pagePadding()).imePadding(), Arrangement.spacedBy(Space.m)) {
    Quiet(t("All settings, also those without a page of their own. The passwords and keys are in it."))
    wrong?.let { Note(t("This is not valid JSON: {detail}", "detail" to it), Tone.Bad) }
    ProblemNote(work.problem)
    OutlinedTextField(
      field, Modifier.fillMaxWidth().weight(1f),
      textStyle = MaterialTheme.typography.bodySmall,
      shape = MaterialTheme.shapes.medium,
      keyboardOptions = KeyboardOptions(autoCorrectEnabled = false, keyboardType = KeyboardType.Ascii),
    )
    Buttons {
      MainButton(t("Save"), {
        wrong = null
        val settings = try {
          Json.parseToJsonElement(field.text.toString()).jsonObject
        } catch (malformed: IllegalArgumentException) {
          wrong = malformed.message.orEmpty().lineSequence().first()
          return@MainButton
        }
        work.start {
          session.take(session.api.replaceSettings(settings, opened))
          onReload()
        }
      }, busy = work.busy, enabled = changed)
      QuietButton(t("Open them again"), onReload, icon = Icons.Refresh, enabled = !work.busy)
    }
  }
}
