// Agrigate, which knows who is at a place such as a milking robot. Whoever comes out there in the
// picture of a camera gets that name.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.api.AgrigateAt
import com.eschouten.aidetector.api.AgrigateTrouble
import com.eschouten.aidetector.api.Camera
import com.eschouten.aidetector.api.Changed
import com.eschouten.aidetector.api.Exit
import com.eschouten.aidetector.api.FoundAgrigate
import com.eschouten.aidetector.api.Kind
import com.eschouten.aidetector.api.Place
import com.eschouten.aidetector.app.Session
import com.eschouten.aidetector.texts.ago
import com.eschouten.aidetector.texts.kind
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.AskedButton
import com.eschouten.aidetector.ui.Block
import com.eschouten.aidetector.ui.Buttons
import com.eschouten.aidetector.ui.Dot
import com.eschouten.aidetector.ui.Field
import com.eschouten.aidetector.ui.Glyph
import com.eschouten.aidetector.ui.Group
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.Line
import com.eschouten.aidetector.ui.LivePicture
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.MainButton
import com.eschouten.aidetector.ui.Note
import com.eschouten.aidetector.ui.Over
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.QuietButton
import com.eschouten.aidetector.ui.SideButton
import com.eschouten.aidetector.ui.SwitchLine
import com.eschouten.aidetector.ui.Tone
import com.eschouten.aidetector.ui.loaded
import com.eschouten.aidetector.ui.rememberWork

@Composable
fun AgrigateParts(kind: Kind) {
  val session = LocalSession.current
  val agrigate = session.snapshot.agrigate
  var editing by remember { mutableStateOf(false) }
  if (agrigate == null || editing) Connect(kind, agrigate) { editing = false } else Places(kind, agrigate) { editing = true }
}

/** Why one would connect it. */
@Composable
fun aboutAgrigate(kind: Kind) =
  t("It knows who is at a milking robot or a feeding station, so {many} get their name automatically.", "many" to kind.many)

// ---- where it is ------------------------------------------------------------------------

@Composable
private fun Connect(kind: Kind, agrigate: AgrigateAt?, onDone: () -> Unit) {
  val session = LocalSession.current
  var address by remember { mutableStateOf(agrigate?.url.orEmpty()) }
  var token by remember { mutableStateOf(agrigate?.token.orEmpty()) }
  var found by remember { mutableStateOf<List<FoundAgrigate>?>(null) }
  val searching = rememberWork()
  val search = {
    searching.start {
      found = session.api.searchAgrigate()
      if (address.isBlank()) address = found?.singleOrNull()?.url.orEmpty()
    }
  }
  LaunchedEffect(Unit) { if (agrigate == null) search() }
  val work = rememberWork()
  val save = {
    work.start {
      session.take(session.api.save(AgrigateAt(address.trim().trimEnd('/'), token.trim().ifEmpty { null })))
      onDone()
    }
  }
  Group("Agrigate", aboutAgrigate(kind)) {
    found?.forEach { each -> Line(each.url, if (each.token) t("Asks for a token") else null, Icons.Agrigate, chosen = each.url == address, onClick = { address = each.url }) }
    Block {
      if (found?.isEmpty() == true) Quiet(t("It was not found on this network. Fill in its address."))
      ProblemNote(searching.problem)
      SideButton(t("Look for it on the network"), search, icon = Icons.Search, busy = searching.busy)
      Field(t("Address"), address, { address = it }, example = "http://192.168.1.10:8080", keyboard = KeyboardType.Uri)
      Field(t("Token"), token, { token = it }, secret = true, help = t("Only when Agrigate asks for one."), onDone = { if (address.isNotBlank()) save() })
      ProblemNote(work.problem)
      Buttons {
        MainButton(t("Connect"), save, busy = work.busy, enabled = address.isNotBlank())
        if (agrigate != null) QuietButton(t("Cancel"), onDone)
      }
    }
  }
}

// ---- its places -------------------------------------------------------------------------

/** How it goes with the names of those who come out in the picture of a camera. */
private fun words(exit: Exit): String {
  val named = exit.named
  return when {
    named != null && named.left > 0 -> t("{named} of the last {left} got their name", "named" to named.named, "left" to named.left)
    exit.at == null -> t("Looking for the exit ({count} left so far)", "count" to exit.letOut)
    exit.marked -> t("You marked the exit")
    else -> t("The exit was found")
  }
}

@Composable
private fun Places(kind: Kind, agrigate: AgrigateAt, onEdit: () -> Unit) {
  val session = LocalSession.current
  val state = loaded("agrigate", session.snapshot) { session.api.agrigate() }
  var open by remember { mutableStateOf<String?>(null) }
  val work = rememberWork()
  Group("Agrigate", t("Show on which cameras they can be seen leaving a place. They get their name there."), action = {
    QuietButton(t("Change"), onEdit)
  }) {
    val value = state.value
    if (value?.trouble != null) Block {
      Note(
        when (value.trouble) {
          AgrigateTrouble.Unreachable -> t("Agrigate does not answer at {address}.", "address" to hostOf(agrigate.url))
          AgrigateTrouble.Token -> t("Agrigate refuses this token.")
        },
        Tone.Warning,
      ) { QuietButton(t("Try again"), state::reload, icon = Icons.Refresh) }
    }
    state.problem?.let { Block { ProblemNote(it) } }
    if (value != null && value.trouble == null && value.places.isEmpty()) Block { Quiet(t("Agrigate has no place yet where it knows who is there.")) }
    value?.places.orEmpty().forEach { place ->
      val about = buildList {
        val what = listOfNotNull(kind(place), place.through)
        if (what.isNotEmpty()) add(what.joinToString(", "))
        if (place.connected == null && value?.trouble == null) add(t("Agrigate has no place of this name any more."))
        place.last?.let { add(t("Last: {name}, {time}", "name" to kind.called(it.name), "time" to ago(it.at))) }
        place.cameras.forEach { (camera, exit) -> add("${session.snapshot.cameraName(camera) ?: camera}: ${words(exit)}") }
      }
      Line(place.name, about.joinToString("\n").ifEmpty { null }, Icons.Agrigate, onClick = { open = place.name }) {
        place.connected?.let { Dot(if (it) Tone.Good else Tone.Bad) }
        Glyph(Icons.Next)
      }
    }
    Block {
      ProblemNote(work.problem)
      AskedButton(
        t("Disconnect Agrigate"), t("Disconnect Agrigate?"),
        t("{many} no longer get their name from it. The names they have are kept.", "many" to kind.many), t("Disconnect"), work, aside = false,
      ) { session.take(session.api.removeAgrigate()) }
    }
  }
  state.value?.places?.find { it.name == open }?.let { PlaceSheet(it, kind) { open = null } }
}

/** On which cameras they come out of a place, and where in the picture. */
@Composable
private fun PlaceSheet(place: Place, kind: Kind, onClose: () -> Unit) {
  val session = LocalSession.current
  val work = rememberWork()
  fun change(ask: suspend Session.() -> Changed) = work.start { session.take(session.ask()) }
  Over(place.name, onClose, width = 760.dp, detail = t("On which cameras can they be seen coming out of here?")) {
    ProblemNote(work.problem)
    session.snapshot.cameras.filter { it.id in kind.recognition?.cameras.orEmpty() }.forEach { camera ->
      val exit = place.cameras[camera.id]
      Group {
        SwitchLine(camera.name, exit != null, { on ->
          change { if (on) api.find(place.name, camera.id) else api.unmark(place.name, camera.id) }
        }, exit?.let(::words), enabled = !work.busy)
        if (exit != null) Block { ExitPicture(place, camera, exit, ::change) }
      }
    }
  }
}

@Composable
private fun ExitPicture(place: Place, camera: Camera, exit: Exit, change: (suspend Session.() -> Changed) -> Unit) {
  LivePicture(camera, Modifier.fillMaxWidth().clip(MaterialTheme.shapes.medium), large = true) {
    PlaceOnPicture(exit.at) { at -> change { api.mark(place.name, camera.id, at) } }
  }
  Quiet(if (exit.at == null) t("The exit is found automatically, from who is seen after they left. Or tap where they come out.") else t("Tap another place if this is not right."))
  if (exit.at != null) QuietButton(t("Find it automatically"), { change { api.find(place.name, camera.id) } }, icon = Icons.Refresh)
}
