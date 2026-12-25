// Everybody with a name, to find one of them by a part of it.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.eschouten.aidetector.LocalPages
import com.eschouten.aidetector.Route
import com.eschouten.aidetector.SettingsPage
import com.eschouten.aidetector.api.Individual
import com.eschouten.aidetector.api.Kind
import com.eschouten.aidetector.api.Overview
import com.eschouten.aidetector.texts.ago
import com.eschouten.aidetector.texts.capital
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.Empty
import com.eschouten.aidetector.ui.Failed
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.Loaded
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.NameTag
import com.eschouten.aidetector.ui.Note
import com.eschouten.aidetector.ui.PageWidth
import com.eschouten.aidetector.ui.Picture
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.SideButton
import com.eschouten.aidetector.ui.Space
import com.eschouten.aidetector.ui.loaded
import com.eschouten.aidetector.ui.margin

/** Everyone of a kind, and what there is to say of them. */
@Composable
fun overview(kind: String): Loaded<Overview> {
  val session = LocalSession.current
  return loaded("individuals/$kind", session.revisions?.individuals) { session.api.overview(kind) }
}

/** Over the parts, for who wants to know where one of them is. */
@Composable
fun SearchPage() {
  val pages = LocalPages.current
  SearchPart(focused = true) { SideButton(t("Close"), pages::back, Modifier.height(76.dp)) }
}

/** Somebody who can be found, and [what] goes on with them now. */
private class Found(val kind: Kind, val one: Individual, val what: String?, val now: Boolean)

@Composable
fun SearchPart(focused: Boolean = false, action: @Composable () -> Unit = {}) {
  val session = LocalSession.current
  val pages = LocalPages.current
  var typed by rememberSaveable { mutableStateOf("") }
  val kinds = session.snapshot.shownKinds
  val matters = attention().value?.run { now + earlier }.orEmpty().filter { it.goesOn }
  val overviews = kinds.map { it to overview(it.id) }
  val everyone = overviews.flatMap { (kind, overview) ->
    val here = overview.value?.cameras.orEmpty().flatMap { it.names }.toSet()
    overview.value?.individuals.orEmpty().map { one ->
      Found(kind, one, matters.find { it.kind == kind.id && it.who.any { who -> who.name == one.name } }?.called, one.name in here)
    }
  }
  val part = typed.trim()
  val shown = everyone.filter { it.one.name.contains(part, ignoreCase = true) }.sortedWith(
    // Who is meant for sure, then who needs something or can be seen, and the numbers by their size.
    compareByDescending<Found> { it.one.name.equals(part, ignoreCase = true) }.thenByDescending { it.what != null }.thenByDescending { it.now }
      .thenBy { it.one.name.toLongOrNull() ?: Long.MAX_VALUE }.thenBy { it.one.name.lowercase() },
  )
  Box(Modifier.fillMaxSize().imePadding(), Alignment.TopCenter) {
    Column(Modifier.widthIn(max = PageWidth.form + margin * 2).fillMaxWidth().padding(horizontal = margin).padding(top = 20.dp), Arrangement.spacedBy(14.dp)) {
      if (everyone.isNotEmpty()) Row(horizontalArrangement = Arrangement.spacedBy(14.dp), verticalAlignment = Alignment.CenterVertically) {
        val numbers = everyone.all { it.one.name.all(Char::isDigit) }
        Large(typed, { typed = it }, numbers, focused, Modifier.weight(1f)) { shown.firstOrNull()?.takeIf { part.isNotEmpty() }?.let { pages.go(Route.One(it.kind.id, it.one.name)) } }
        action()
      } else Row(Modifier.fillMaxWidth(), Arrangement.End) { action() }
      LazyColumn(Modifier.weight(1f)) {
        overviews.forEach { (kind, overview) ->
          overview.problem?.let { item("problem/${kind.id}") { Failed(it, overview::reload) } }
          if (part.isEmpty()) overview.value?.let { value -> item("before/${kind.id}") { Before(kind, value) } }
        }
        if (shown.isEmpty() && everyone.isNotEmpty()) item("nobody") { Quiet(t("Nobody has this name.")) }
        items(shown, { "${it.kind.id}/${it.one.name}" }) { found -> Result(found) { pages.go(Route.One(found.kind.id, found.one.name)) } }
      }
    }
  }
}

/** Large enough to type a number in with gloves on. */
@Composable
private fun Large(value: String, onChange: (String) -> Unit, numbers: Boolean, focused: Boolean, modifier: Modifier, onDone: () -> Unit) {
  val focus = remember { FocusRequester() }
  LaunchedEffect(Unit) { if (focused) focus.requestFocus() }
  val colors = MaterialTheme.colorScheme
  val style = MaterialTheme.typography.displaySmall
  val hint = if (numbers) t("Number") else t("Name")
  BasicTextField(
    value, { onChange(it.take(40)) },
    modifier.focusRequester(focus).height(76.dp).clip(MaterialTheme.shapes.large).background(colors.secondaryContainer).semantics { contentDescription = hint },
    textStyle = style.copy(colors.onSecondaryContainer), singleLine = true, cursorBrush = SolidColor(colors.onSecondaryContainer),
    keyboardOptions = KeyboardOptions(keyboardType = if (numbers) KeyboardType.Number else KeyboardType.Text, imeAction = ImeAction.Search),
    keyboardActions = KeyboardActions { onDone() },
  ) { typing ->
    Box(Modifier.padding(horizontal = 22.dp), Alignment.CenterStart) {
      if (value.isEmpty()) Text(hint, color = colors.onSurfaceVariant.copy(alpha = 0.6f), maxLines = 1, style = style)
      typing()
    }
  }
}

@Composable
private fun Result(found: Found, onClick: () -> Unit) = Column {
  val session = LocalSession.current
  Row(Modifier.fillMaxWidth().clickable(onClick = onClick).padding(vertical = Space.m), Arrangement.spacedBy(14.dp), Alignment.CenterVertically) {
    Picture(found.one.shown.firstOrNull()?.let { session.api.picture(found.kind.id, it.id) }, null, Modifier.size(76.dp).clip(MaterialTheme.shapes.medium))
    NameTag(found.one.name, 30.sp)
    Column(Modifier.weight(1f)) {
      val last = found.one.last
      Text(session.snapshot.cameraName(last?.camera) ?: t("Not seen recently"), maxLines = 1, overflow = TextOverflow.Ellipsis, style = MaterialTheme.typography.labelLarge)
      val state = found.what ?: if (found.now) t("Now on camera") else last?.let { capital(ago(it.at)) }
      if (state != null) Quiet(state)
    }
  }
  HorizontalDivider()
}

/** Why there is nobody, or nobody gets a name yet without a person. */
@Composable
private fun Before(kind: Kind, overview: Overview) {
  val pages = LocalPages.current
  val recognition = kind.recognition
  if (overview.individuals.isEmpty()) {
    val how = when {
      recognition == null -> t("Recognition is off. Turn it on in the settings.")
      recognition.recognises -> t("Tap {a} on a camera and say who it is. From then on it is recognised.", "a" to kind.a)
      else -> t("Tap {a} on a camera and say who it is.", "a" to kind.a)
    }
    return Empty(Icons.Names, t("No names yet."), how) {
      if (recognition == null) SideButton(t("How they are recognised"), { pages.go(Route.Setting(SettingsPage.Recognising)) })
      else SideButton(t("Look at the cameras"), { pages.go(Route.Site()) }, icon = Icons.Live)
    }
  }
  if (recognition?.recognises == true) overview.onlySuggested?.let { Note(suggested(it, kind), modifier = Modifier.padding(bottom = Space.s)) }
}

private fun suggested(on: Overview.When, kind: Kind): String {
  val many = "many" to kind.many
  return when (on) {
    Overview.When.Always -> t("Names are only suggested for now, for you to confirm. This ends once enough {many} have been seen on several days.", many)
    Overview.When.ByDay -> t("By day, names are only suggested for now. This ends once enough {many} have been seen on several days.", many)
    Overview.When.AtNight -> t("In the dark, names are only suggested for now. This ends once enough {many} have been seen on several nights.", many)
  }
}
