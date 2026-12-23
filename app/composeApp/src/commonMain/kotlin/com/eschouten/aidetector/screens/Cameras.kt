// The cameras: which there are, and adding or changing one.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.size
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.Editable
import com.eschouten.aidetector.LocalPages
import com.eschouten.aidetector.Route
import com.eschouten.aidetector.SettingsPage
import com.eschouten.aidetector.Unsaved
import com.eschouten.aidetector.api.Api
import com.eschouten.aidetector.api.Camera
import com.eschouten.aidetector.api.CameraChange
import com.eschouten.aidetector.api.CameraLogin
import com.eschouten.aidetector.api.CameraStream
import com.eschouten.aidetector.api.FoundCamera
import com.eschouten.aidetector.api.FoundCameras
import com.eschouten.aidetector.app.Session
import com.eschouten.aidetector.texts.counted
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.AskedButton
import com.eschouten.aidetector.ui.Block
import com.eschouten.aidetector.ui.Buttons
import com.eschouten.aidetector.ui.Card
import com.eschouten.aidetector.ui.CheckLine
import com.eschouten.aidetector.ui.Dot
import com.eschouten.aidetector.ui.Empty
import com.eschouten.aidetector.ui.Field
import com.eschouten.aidetector.ui.Group
import com.eschouten.aidetector.ui.IconAction
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.Line
import com.eschouten.aidetector.ui.LivePicture
import com.eschouten.aidetector.ui.LocalScope
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.MainButton
import com.eschouten.aidetector.ui.Page
import com.eschouten.aidetector.ui.Pick
import com.eschouten.aidetector.ui.Picture
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.QuietButton
import com.eschouten.aidetector.ui.Section
import com.eschouten.aidetector.ui.SideButton
import com.eschouten.aidetector.ui.Space
import com.eschouten.aidetector.ui.Work
import com.eschouten.aidetector.ui.rememberWork
import kotlinx.coroutines.CoroutineScope

@Composable
fun CamerasPage() {
  val session = LocalSession.current
  val pages = LocalPages.current
  val cameras = session.snapshot.cameras
  val add = { pages.go(Route.Edit(Editable.Camera)) }
  Page(SettingsPage.Cameras.title, actions = { IconAction(Icons.Add, t("Add cameras"), add) }) {
    if (cameras.isEmpty()) Empty(Icons.Live, t("No cameras yet"), t("Cameras on the same network are found automatically.")) {
      MainButton(t("Add cameras"), add, icon = Icons.Add)
    } else Group {
      cameras.forEach { camera ->
        val (tone, words) = health(camera, session.status)
        Line(camera.name, words, onClick = { pages.go(Route.Edit(Editable.Camera, camera.id)) }) { Dot(tone) }
      }
      Line(t("Add cameras"), icon = Icons.Add, onClick = add)
    }
  }
}

@Composable
fun CameraEditor(id: String?) {
  val pages = LocalPages.current
  val camera = LocalSession.current.snapshot.camera(id)
  when {
    camera != null -> OneCamera(camera)
    id != null -> GonePage(t("This camera no longer exists."))
    else -> Page(t("Add cameras")) { NewCameras { pages.done() } }
  }
}

// ---- the address of a camera ------------------------------------------------------------

/** What stands before the host in `rtsp://user:password@192.168.1.20/stream`. */
private fun loginOf(source: String): Pair<String, String> {
  val login = source.substringAfter("://", "").substringBefore('/').substringBeforeLast('@', "")
  return login.substringBefore(':') to login.substringAfter(':', "")
}

/** The address as it can be shown to anybody. */
internal fun withoutLogin(source: String): String {
  val (scheme, rest) = source.substringBefore("://") to source.substringAfter("://")
  val host = rest.substringBefore('/')
  return if ("://" in source) "$scheme://${host.substringAfterLast('@')}${rest.removePrefix(host)}" else source
}

internal fun hostOf(address: String): String =
  withoutLogin(address).substringAfter("://").substringBefore('/').let { if (it.count { c -> c == ':' } == 1) it.substringBefore(':') else it }

// ---- a camera that shows itself before it is saved --------------------------------------

/** Where a camera is, and what it shows there. Only what showed a picture can be saved. */
@Stable
private class Candidate(private val api: Api, scope: CoroutineScope, address: String, login: Pair<String, String>, val otherwise: String = "") {
  var address by mutableStateOf(address)

  /** What a person calls it; [otherwise] when they do not call it anything. */
  var name by mutableStateOf("")
  var user by mutableStateOf(login.first)
  var password by mutableStateOf(login.second)
  val work = Work(scope)
  var stream by mutableStateOf<CameraStream?>(null)
    private set
  var check by mutableStateOf<String?>(null)
    private set

  /** Asks it for a picture: of one channel, or of the first. */
  fun look(channel: String? = null) = work.start {
    check = null
    val found = api.connect(CameraLogin(address, user.trim(), password, channel))
    stream = found
    check = api.check(found.source).id
  }

  fun change(name: String = this.name.ifBlank { otherwise }) = stream!!.let { CameraChange(name.trim(), it.source, it.onvif, check) }
}

/** What it shows, or how far it got. */
@Composable
private fun Shown(candidate: Candidate, modifier: Modifier = Modifier) {
  val api = LocalSession.current.api
  val check = candidate.check
  val shape = modifier.fillMaxWidth().aspectRatio(16f / 9)
  if (check != null) Picture(api.checkPicture(check), candidate.name.ifBlank { candidate.otherwise }, shape, ContentScale.Fit)
  else if (candidate.work.busy) Box(shape, Alignment.Center) {
    Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(Space.m)) {
      CircularProgressIndicator(Modifier.size(28.dp), strokeWidth = 3.dp)
      Quiet(t("Waiting for a picture of {address}…", "address" to hostOf(candidate.address)))
    }
  }
}

/** A recorder with more cameras has a channel for each. */
@Composable
private fun Channels(candidate: Candidate) {
  val stream = candidate.stream ?: return
  if (stream.channels.size > 1) Pick(t("Channel"), stream.channels.map { it.id to it.name }, stream.onvif?.profile, candidate::look, icon = Icons.Live)
}

@Composable
private fun Login(user: String, onUser: (String) -> Unit, password: String, onPassword: (String) -> Unit, onDone: () -> Unit) {
  Field(t("User name"), user, onUser, keyboard = KeyboardType.Ascii)
  Field(t("Password"), password, onPassword, secret = true, onDone = onDone)
}

// ---- adding -----------------------------------------------------------------------------

/** Finds the cameras on the network, or takes an address, and adds those that show a picture. */
@Composable
fun NewCameras(onAdded: () -> Unit) {
  val session = LocalSession.current
  val scope = LocalScope.current
  val candidates = remember { mutableStateListOf<Candidate>() }
  Unsaved(candidates.isNotEmpty())
  if (candidates.isEmpty()) Choosing { chosen, login ->
    val taken = session.snapshot.cameras.mapTo(mutableSetOf()) { it.name }
    chosen.forEachIndexed { index, camera ->
      val name = camera.name.ifBlank { t("Camera {number}", "number" to session.snapshot.cameras.size + index + 1) }
      val free = generateSequence(2) { it + 1 }.map { "$name $it" }.let { sequenceOf(name) + it }.first(taken::add)
      candidates += Candidate(session.api, scope, camera.address, login, free).also { it.look() }
    }
  } else Looking(candidates, onAdded)
}

@Composable
private fun Choosing(onConnect: (List<FoundCamera>, Pair<String, String>) -> Unit) {
  val session = LocalSession.current
  var found by remember { mutableStateOf<FoundCameras?>(null) }
  val typed = remember { mutableStateListOf<FoundCamera>() }
  val chosen = remember { mutableStateListOf<FoundCamera>() }
  var address by remember { mutableStateOf("") }
  var user by remember { mutableStateOf("") }
  var password by remember { mutableStateOf("") }
  val searching = rememberWork()
  val search = { searching.start { found = session.api.searchCameras() } }
  LaunchedEffect(Unit) { search() }
  val listed = found?.cameras.orEmpty() + typed
  val connect = { if (chosen.isNotEmpty()) onConnect(chosen, user to password) }
  val add = {
    if (address.isNotBlank()) {
      val camera = FoundCamera(withoutLogin(address.trim()), "")
      loginOf(address.trim()).takeIf { it.first.isNotEmpty() }?.let { (name, secret) ->
        user = name
        password = secret
      }
      typed += camera
      chosen += camera
      address = ""
    }
  }

  Group(t("On the network"), action = {
    if (!searching.busy) QuietButton(t("Search again"), search, icon = Icons.Refresh)
  }) {
    listed.forEach { camera ->
      val host = hostOf(camera.address)
      val added = session.snapshot.cameras.filter { hostOf(it.source) == host }
      CheckLine(
        camera.name.ifEmpty { if (camera.address.startsWith("rtsp")) camera.address else host },
        camera in chosen,
        { on -> if (on) chosen += camera else chosen -= camera },
        detail = when {
          added.isNotEmpty() -> t("{address}, added as {names}", "address" to host, "names" to added.joinToString { it.name })
          else -> host.takeIf { camera.name.isNotEmpty() }
        },
      )
    }
    if (searching.busy) Block {
      Row(horizontalArrangement = Arrangement.spacedBy(Space.m), verticalAlignment = Alignment.CenterVertically) {
        CircularProgressIndicator(Modifier.size(20.dp), strokeWidth = 2.dp)
        Quiet(t("Looking for cameras…"))
      }
    } else if (listed.isEmpty()) Block {
      Quiet(t("No cameras were found. Are they on, and on the same network as the computer of AI Detector? You can also fill in an address."))
    } else if (found?.complete == false) Block {
      Quiet(t("There may be more: part of the network could not be searched."))
    }
  }
  ProblemNote(searching.problem)
  Section(t("Not in the list?")) {
    Field(
      t("Address"), address, { address = it }, example = "192.168.1.20", keyboard = KeyboardType.Uri, onDone = add,
      help = t("Of the camera, or of its stream, which begins with rtsp://"),
    )
    SideButton(t("Add to the list"), add, icon = Icons.Add, enabled = address.isNotBlank())
  }
  if (chosen.isNotEmpty()) Section(t("Login"), t("The login of the camera itself, as in its own app. Leave this empty when it asks for none.")) {
    Login(user, { user = it }, password, { password = it }, connect)
  }
  Buttons {
    MainButton(
      if (chosen.isEmpty()) t("Connect") else counted(chosen.size, "Connect {count} camera", "Connect {count} cameras"),
      connect, enabled = chosen.isNotEmpty(),
    )
  }
}

/** Is this what it should show, and what is it called? */
@Composable
private fun Looking(candidates: MutableList<Candidate>, onAdded: () -> Unit) {
  val session = LocalSession.current
  val saving = rememberWork()
  val ready = candidates.filter { it.check != null }
  Quiet(t("Give each camera a name that tells you where it is."))
  candidates.forEach { candidate ->
    Card {
      Shown(candidate)
      Block {
        if (candidate.work.problem != null) {
          ProblemNote(candidate.work.problem)
          Field(t("Address"), candidate.address, { candidate.address = it }, keyboard = KeyboardType.Uri)
          Login(candidate.user, { candidate.user = it }, candidate.password, { candidate.password = it }) { candidate.look() }
        } else {
          Field(t("Name"), candidate.name, { candidate.name = it.take(80) }, example = candidate.otherwise)
          Channels(candidate)
        }
        Buttons {
          if (candidate.work.problem != null) SideButton(t("Try again"), { candidate.look() }, icon = Icons.Refresh)
          QuietButton(t("Do not add"), { candidates -= candidate }, enabled = !saving.busy)
        }
      }
    }
  }
  ProblemNote(saving.problem)
  Buttons {
    MainButton(
      if (ready.isEmpty()) t("Add") else counted(ready.size, "Add {count} camera", "Add {count} cameras"),
      {
        saving.start {
          ready.forEach { camera ->
            session.take(session.api.save(camera.change(), null))
            candidates -= camera
          }
          if (candidates.isEmpty()) onAdded()
        }
      },
      busy = saving.busy,
      enabled = ready.isNotEmpty() && candidates.none { it.work.busy },
    )
    QuietButton(t("Choose others"), { candidates.clear() }, enabled = !saving.busy)
  }
}

// ---- changing ---------------------------------------------------------------------------

@Composable
private fun OneCamera(camera: Camera) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val scope = LocalScope.current
  var name by remember { mutableStateOf(camera.name) }
  var other by remember { mutableStateOf<Candidate?>(null) }
  val work = rememberWork()
  val moved = other?.takeIf { it.check != null }
  Unsaved(name != camera.name || moved != null)
  Page(camera.name) {
    val place = Modifier.fillMaxWidth().clip(MaterialTheme.shapes.large)
    if (other == null) LivePicture(camera, place, large = true) else Shown(other!!, place)
    Field(t("Name"), name, { name = it.take(80) })
    Group(t("Connection")) {
      val candidate = other
      if (candidate == null) Line(withoutLogin(camera.source), icon = Icons.Link) {
        QuietButton(t("Change"), {
          val address = withoutLogin(camera.onvif?.address ?: camera.source)
          other = Candidate(session.api, scope, address, loginOf(camera.source), camera.name)
        })
      } else Block {
        Field(t("Address"), candidate.address, { candidate.address = it }, keyboard = KeyboardType.Uri)
        Login(candidate.user, { candidate.user = it }, candidate.password, { candidate.password = it }) { candidate.look() }
        Channels(candidate)
        ProblemNote(candidate.work.problem)
        Buttons {
          SideButton(t("Connect"), { candidate.look() }, busy = candidate.work.busy, enabled = candidate.address.isNotBlank())
          QuietButton(t("Leave unchanged"), { other = null })
        }
      }
    }
    ProblemNote(work.problem)
    Buttons {
      MainButton(
        t("Save"),
        {
          work.start {
            val change = moved?.change(name) ?: CameraChange(name.trim(), camera.source, camera.onvif)
            session.take(session.api.save(change, camera.id))
            pages.done()
          }
        },
        busy = work.busy,
        enabled = name.isNotBlank() && (name != camera.name || moved != null),
      )
      AskedButton(
        t("Remove this camera"),
        t("Remove {name}?", "name" to camera.name),
        t("It is no longer watched. Its recordings are kept."),
        t("Remove"),
        work,
      ) {
        session.take(session.api.removeCamera(camera.id))
        pages.done()
      }
    }
  }
}
