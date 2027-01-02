// Agrigate, which passes on what other systems know: what is to come for somebody, and who is at a
// place such as a milking robot. Whoever comes out there in the picture of a camera gets that name.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.api.AgrigateAt
import com.eschouten.aidetector.api.AgrigateState
import com.eschouten.aidetector.api.AgrigateTrouble
import com.eschouten.aidetector.api.Camera
import com.eschouten.aidetector.api.Changed
import com.eschouten.aidetector.api.Exit
import com.eschouten.aidetector.api.FoundAgrigate
import com.eschouten.aidetector.api.Kind
import com.eschouten.aidetector.api.Place
import com.eschouten.aidetector.api.Snapshot
import com.eschouten.aidetector.api.Upstream
import com.eschouten.aidetector.app.Session
import com.eschouten.aidetector.texts.ago
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.AskedButton
import com.eschouten.aidetector.ui.Block
import com.eschouten.aidetector.ui.Buttons
import com.eschouten.aidetector.ui.ChoiceLine
import com.eschouten.aidetector.ui.Dot
import com.eschouten.aidetector.ui.Field
import com.eschouten.aidetector.ui.Glyph
import com.eschouten.aidetector.ui.Group
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.Line
import com.eschouten.aidetector.ui.LivePicture
import com.eschouten.aidetector.ui.Loaded
import com.eschouten.aidetector.ui.LocalPlatform
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.MainButton
import com.eschouten.aidetector.ui.Over
import com.eschouten.aidetector.ui.Page
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.QuietButton
import com.eschouten.aidetector.ui.SideButton
import com.eschouten.aidetector.ui.SwitchLine
import com.eschouten.aidetector.ui.Tone
import com.eschouten.aidetector.ui.loaded
import com.eschouten.aidetector.ui.rememberWork
import kotlin.time.Duration.Companion.seconds

private const val DOWNLOAD = "https://github.com/ESchouten/agrigate/releases/latest"

/** The kind that Agrigate knows, when something here is about them. */
val Snapshot.agrigated: Kind? get() = kinds.find { kind -> kind.agrigate && (kind.recognition != null || detectors.any { it.kind == kind.id }) }

@Composable
fun AgrigatePage() {
  val kind = LocalSession.current.snapshot.agrigated ?: return
  Page("Agrigate") { Providers(kind) }
}

/** What other systems know of individuals: what is to come for them, and where they are, so that nobody
 *  has to name them by hand. Agrigate is the one there is, and is looked for on the network as long as
 *  none is connected. */
@Composable
fun Providers(kind: Kind) {
  val agrigate = LocalSession.current.snapshot.agrigate
  var editing by remember { mutableStateOf(false) }
  val about = listOfNotNull(
    t("Agrigate reads what milking robots and management systems know. The app then shows what is coming up, and in an alert who it can be."),
    t("It also knows who is at a milking robot or a feeding station, so {many} get their name automatically.", "many" to kind.many).takeIf { kind.recognition != null },
  ).joinToString(" ")
  when {
    editing -> Group { Connection(kind, agrigate) { editing = false } }
    agrigate == null -> Group(about = about) { NotConnected { editing = true } }
    else -> Connected(kind, agrigate) { editing = true }
  }
}

// ---- where it is ------------------------------------------------------------------------

private fun computerAt(address: String) = hostOf(address).let { if (it == "localhost") t("This computer") else it }

@Composable
private fun search(): Loaded<List<FoundAgrigate>> {
  val session = LocalSession.current
  return loaded("agrigate/search", once = true) { session.api.searchAgrigate() }
}

@Composable
private fun NotConnected(onEdit: () -> Unit) {
  val session = LocalSession.current
  val search = search()
  val found = search.value.orEmpty()
  // The only one there is, is the one that is meant.
  val only = found.singleOrNull()?.takeIf { !it.token }
  val work = rememberWork()
  Line(
    "Agrigate",
    when {
      found.isNotEmpty() -> t("Found: {address}", "address" to found.joinToString { computerAt(it.url) })
      search.busy -> t("Looking for it on the network…")
      else -> t("It was not found on this network.")
    },
    Icons.Agrigate,
  ) {
    val connect = {
      if (only == null || work.problem != null) onEdit()
      else work.start { session.take(session.api.save(AgrigateAt(only.url))) }
    }
    SideButton(t("Connect"), connect, busy = work.busy || (search.busy && found.isEmpty()))
  }
  if (work.problem != null) Block { ProblemNote(work.problem) }
  if (found.isEmpty() && !search.busy) Block { NoneYet() }
}

/** For who does not have Agrigate. */
@Composable
private fun NoneYet() {
  val platform = LocalPlatform.current
  QuietButton(t("No Agrigate yet? Download it here"), { platform.open(DOWNLOAD) }, icon = Icons.Link)
}

@Composable
private fun Connection(kind: Kind, agrigate: AgrigateAt?, onDone: () -> Unit) {
  val session = LocalSession.current
  val search = search()
  val found = search.value.orEmpty()
  var address by remember { mutableStateOf(agrigate?.url ?: found.singleOrNull()?.url.orEmpty()) }
  var token by remember { mutableStateOf(agrigate?.token.orEmpty()) }
  val work = rememberWork()
  val save = {
    work.start {
      session.take(session.api.save(AgrigateAt(address.trim().trimEnd('/'), token.trim().ifEmpty { null })))
      onDone()
    }
  }
  found.forEach { each -> ChoiceLine(computerAt(each.url), each.url == address, { address = each.url }, if (each.token) t("Asks for a token") else null) }
  Block {
    if (found.isEmpty() && !search.busy) {
      Quiet(t("It was not found on this network. Fill in its address."))
      if (agrigate == null) NoneYet()
    }
    ProblemNote(search.problem)
    SideButton(t("Look for it on the network"), search::reload, icon = Icons.Search, busy = search.busy)
    Field(t("Address"), address, { address = it }, example = "http://192.168.1.10:8099", keyboard = KeyboardType.Uri)
    Field(t("Token"), token, { token = it }, secret = true, help = t("Only when Agrigate asks for one."), onDone = { if (address.isNotBlank()) save() })
    ProblemNote(work.problem)
    Buttons {
      MainButton(t("Connect"), save, busy = work.busy, enabled = address.isNotBlank())
      QuietButton(t("Cancel"), onDone, enabled = !work.busy)
      if (agrigate != null) AskedButton(
        t("Disconnect Agrigate"), t("Disconnect Agrigate?"),
        t("The app no longer shows what it knows. The present names are kept."), t("Disconnect"), work,
      ) {
        session.take(session.api.removeAgrigate())
        onDone()
      }
    }
  }
}

// ---- how it goes ------------------------------------------------------------------------

@Composable
private fun Connected(kind: Kind, agrigate: AgrigateAt, onEdit: () -> Unit) {
  val session = LocalSession.current
  // Who was somewhere last changes all day.
  val state = loaded("agrigate", session.snapshot, every = 5.seconds) { session.api.agrigate() }.value
  val trouble = when (state?.trouble) {
    AgrigateTrouble.Unreachable -> t("Agrigate does not answer at {address}.", "address" to hostOf(agrigate.url))
    AgrigateTrouble.Token -> t("Agrigate refuses the token.")
    null -> null
  }
  Group {
    Line("Agrigate", trouble ?: computerAt(agrigate.url), Icons.Agrigate, tone = trouble?.let { Tone.Bad }) { QuietButton(t("Change"), onEdit) }
    state?.upstreams.orEmpty().forEach { upstream ->
      val (tone, words) = health(upstream)
      Line(upstream.name, listOfNotNull(words, upstream.said).joinToString("\n"), Icons.Storage, tone.takeIf { it == Tone.Bad || it == Tone.Warning }) { Dot(tone) }
    }
  }
  if (kind.recognition != null && state != null && (state.places.isNotEmpty() || trouble == null)) {
    Group(t("Places"), t("Show on which cameras they can be seen leaving a place. They get their name there.")) { Places(kind, state) }
  }
}

private fun health(upstream: Upstream): Pair<Tone, String> = when (upstream.fault) {
  Upstream.Fault.Refused -> Tone.Bad to t("The login is not accepted. Change it in Agrigate.")
  Upstream.Fault.Unreachable -> Tone.Bad to t("Does not answer.")
  Upstream.Fault.Unexpected -> Tone.Warning to t("Answers, but Agrigate cannot read everything.")
  null -> if (upstream.connected) Tone.Good to t("Works.") else Tone.Quiet to t("Agrigate is connecting.")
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
private fun Places(kind: Kind, state: AgrigateState) {
  val session = LocalSession.current
  var open by remember { mutableStateOf<String?>(null) }
  if (state.places.isEmpty()) Block { Quiet(t("Agrigate has no place yet where it knows who is there.")) }
  state.places.forEach { place ->
    val about = buildList {
      val what = listOfNotNull(place.kind, place.through)
      if (what.isNotEmpty()) add(what.joinToString(", "))
      if (place.connected == null && state.trouble == null) add(t("Agrigate has no place of this name any more."))
      place.last?.let { add(t("Last: {name}, {time}", "name" to kind.called(it.name), "time" to ago(it.at))) }
      if (place.cameras.isEmpty()) add(t("No camera chosen"))
      place.cameras.forEach { (camera, exit) -> add("${session.snapshot.cameraName(camera) ?: camera}: ${words(exit)}") }
    }
    Line(place.name, about.joinToString("\n"), Icons.Exit, onClick = { open = place.name }) {
      place.connected?.let { Dot(if (it) Tone.Good else Tone.Bad) }
      Glyph(Icons.Next)
    }
  }
  state.places.find { it.name == open }?.let { PlaceSheet(it, kind) { open = null } }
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
  LivePicture(camera, Modifier.fillMaxWidth().clip(MaterialTheme.shapes.medium), whole = true, marks = false) {
    PlaceOnPicture(exit.at) { at -> change { api.mark(place.name, camera.id, at) } }
  }
  Quiet(if (exit.at == null) t("The exit is found automatically, from who is seen after they left. Or tap where they come out.") else t("Tap another place if this is not right."))
  if (exit.at != null) QuietButton(t("Find it automatically"), { change { api.find(place.name, camera.id) } }, icon = Icons.Refresh)
}
