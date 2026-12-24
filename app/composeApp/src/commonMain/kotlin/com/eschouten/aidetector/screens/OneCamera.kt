package com.eschouten.aidetector.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.Editable
import com.eschouten.aidetector.LocalPages
import com.eschouten.aidetector.Route
import com.eschouten.aidetector.SettingsPage
import com.eschouten.aidetector.api.Camera
import com.eschouten.aidetector.api.Filter
import com.eschouten.aidetector.api.LiveIdentity
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.Empty
import com.eschouten.aidetector.ui.Group
import com.eschouten.aidetector.ui.IconAction
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.Line
import com.eschouten.aidetector.ui.LivePicture
import com.eschouten.aidetector.ui.LocalRoom
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.Note
import com.eschouten.aidetector.ui.PageFrame
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.QuietButton
import com.eschouten.aidetector.ui.Section
import com.eschouten.aidetector.ui.Space
import com.eschouten.aidetector.ui.Tone
import com.eschouten.aidetector.ui.pagePadding

/** One camera as large as there is room for, and what there is to know of it. */
@Composable
fun CameraPage(id: String) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val room = LocalRoom.current
  val camera = session.snapshot.camera(id)
  if (camera == null) {
    PageFrame(t("Camera")) { Empty(Icons.NoConnection, t("This camera no longer exists."), t("It was removed.")) }
    return
  }
  var naming by remember { mutableStateOf<LiveIdentity?>(null) }
  PageFrame(
    camera.name,
    detail = health(camera, session.status).second,
    actions = { IconAction(Icons.Settings, t("Change this camera"), { pages.go(Route.Edit(Editable.Camera, id)) }) },
  ) {
    val picture = @Composable { Large(camera, naming?.sighting) { naming = it } }
    if (room.both) Row(Modifier.fillMaxSize().padding(pagePadding()), Arrangement.spacedBy(Space.xl)) {
      Column(Modifier.weight(1f).verticalScroll(rememberScrollState())) { picture() }
      Column(Modifier.width(340.dp).verticalScroll(rememberScrollState()), Arrangement.spacedBy(Space.xl)) { Beside(camera) }
    } else {
      Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(pagePadding()), Arrangement.spacedBy(Space.xl)) {
        picture()
        Beside(camera)
      }
    }
  }
  naming?.let { NamingSheet(it.kind, it) { naming = null } }
}

@Composable
private fun Large(camera: Camera, chosen: String?, onSeen: (LiveIdentity) -> Unit) = Column(verticalArrangement = Arrangement.spacedBy(Space.m)) {
  val session = LocalSession.current
  LivePicture(camera, Modifier.fillMaxWidth().clip(MaterialTheme.shapes.large), large = true, chosen = setOfNotNull(chosen), onSeen = onSeen)
  Here(camera, onSeen, everyone = true)
  val seen = session.live.frames(camera.id).flatMap { it.boxes }.mapNotNull { it.identity?.kind }.toSet()
  session.snapshot.kinds.filter { it.id in seen }.forEach { Quiet(t("Tap {a} in the picture to say who it is.", "a" to it.a)) }
  concerns(session.status, session.snapshot).filter { it.camera == camera.id }.forEach { Note(it.text, Tone.Warning) }
}

@Composable
private fun Beside(camera: Camera) {
  val session = LocalSession.current
  val pages = LocalPages.current
  if (camera.detectors.isNotEmpty()) LastDays(camera.id)
  Group(t("What is looked for here"), if (camera.detectors.isEmpty()) t("Nothing yet: this camera only shows live.") else null) {
    session.snapshot.detectorsOf(camera).forEach { detector ->
      Line(detector.name, icon = Icons.Detector, onClick = { pages.go(Route.Edit(Editable.Detector, detector.id)) })
    }
    session.snapshot.kindsOn(camera).forEach { kind ->
      Line(t("{many} with a name", "many" to kind.many), icon = Icons.Names, onClick = { pages.go(Route.Setting(SettingsPage.Recognising)) })
    }
    if (camera.detectors.isEmpty()) Line(t("Choose what to look for"), icon = Icons.Add, onClick = { pages.go(Route.Edit(Editable.Detector)) })
  }
  val filter = Filter(camera = camera.id)
  val items = listed(filter).items.orEmpty().take(6)
  val names = categoryNames()
  if (items.isNotEmpty()) Section(t("Recorded here"), action = { QuietButton(t("All"), { pages.go(Route.Recordings(filter)) }) }) {
    items.forEach { recording ->
      RecordingLine(recording, names.of(recording), withDay = true) {
        pages.go(Route.Recordings(filter))
        pages.go(Route.OneRecording(recording.id))
      }
    }
  }
}
