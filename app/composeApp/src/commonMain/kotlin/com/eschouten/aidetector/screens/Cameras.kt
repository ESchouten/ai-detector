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
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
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
import com.eschouten.aidetector.api.Changed
import com.eschouten.aidetector.api.FoundCamera
import com.eschouten.aidetector.api.Problem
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
import com.eschouten.aidetector.ui.Inside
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
import com.eschouten.aidetector.ui.loaded
import com.eschouten.aidetector.ui.rememberWork
import io.ktor.http.decodeURLPart
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withPermit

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

/** What a camera may ask for before it shows anything. */
internal data class Login(val user: String = "", val password: String = "")

/** What stands before the host in `rtsp://user:password@192.168.1.20/stream`. */
internal fun loginOf(address: String): Login {
  val login = address.substringAfter("://").substringBefore('/').substringBeforeLast('@', "")

  // A sign that means something in an address is written as %40 there.
  fun plain(part: String) = runCatching { part.decodeURLPart() }.getOrDefault(part)
  return Login(plain(login.substringBefore(':')), plain(login.substringAfter(':', "")))
}

/** The address as it can be shown to anybody. */
internal fun withoutLogin(address: String): String {
  val scheme = if ("://" in address) address.substringBefore("://") + "://" else ""
  val rest = address.removePrefix(scheme)
  val host = rest.substringBefore('/')
  return scheme + host.substringAfterLast('@') + rest.removePrefix(host)
}

internal fun hostOf(address: String): String =
  withoutLogin(address).substringAfter("://").substringBefore('/').let { if (it.count { c -> c == ':' } == 1) it.substringBefore(':') else it }

// ---- a camera that shows itself before it is saved --------------------------------------

/** Where a camera is, and what it shows there, once it has its turn. Only what showed a picture
 *  can be saved. */
@Stable
private class Candidate(
  private val api: Api, scope: CoroutineScope, address: String, val otherwise: String, private val turns: Semaphore = Semaphore(1),
) {
  var address by mutableStateOf(withoutLogin(address))
  var login by mutableStateOf(loginOf(address))

  /** What a person calls it; [otherwise] when they do not call it anything. */
  var name by mutableStateOf("")
  val work = Work(scope)
  var stream by mutableStateOf<CameraStream?>(null)
    private set
  var check by mutableStateOf<String?>(null)
    private set

  /** It wants a login first. That is a question to a person, and nothing that went wrong. */
  val asks get() = work.problem?.code == Problem.CAMERA_LOGIN_REFUSED

  /** Asks it for a picture: of one channel, or of the first. */
  fun look(channel: String? = null) = work.start {
    check = null
    if (withoutLogin(address) != address) {
      login = loginOf(address)
      address = withoutLogin(address)
    }
    turns.withPermit {
      val found = api.connect(CameraLogin(address, login.user.trim(), login.password, channel))
      stream = found
      check = api.check(found.source).id
    }
  }

  /** Saves it in the place of camera [id], or as a new one. Who took their time to give it a name
   *  has it look once more. */
  suspend fun save(name: String = this.name.ifBlank { otherwise }, id: String? = null): Changed {
    val (source, _, onvif) = stream!!
    suspend fun saved() = api.save(CameraChange(name.trim(), source, onvif, check), id)
    return try {
      saved()
    } catch (old: Problem) {
      if (old.code != Problem.CAMERA_CHECK_AGAIN) throw old
      check = api.check(source).id
      saved()
    }
  }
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
private fun LoginFields(login: Login, onChange: (Login) -> Unit, onDone: () -> Unit) {
  Field(t("User name"), login.user, { onChange(login.copy(user = it)) }, keyboard = KeyboardType.Ascii)
  Field(t("Password"), login.password, { onChange(login.copy(password = it)) }, secret = true, onDone = onDone)
}

// ---- adding -----------------------------------------------------------------------------

/** Finds the cameras on the network, or takes an address, and adds those that show a picture. */
@Composable
fun NewCameras(onAdded: () -> Unit) {
  val session = LocalSession.current
  val scope = LocalScope.current
  val candidates = remember { mutableStateListOf<Candidate>() }
  Unsaved(candidates.isNotEmpty())
  if (candidates.isEmpty()) Choosing { chosen ->
    val names = session.snapshot.cameras.mapTo(mutableListOf()) { it.name }
    // A farm may have dozens, more than its computer can open at once.
    val turns = Semaphore(2)
    chosen.forEach { camera ->
      names += free(camera.name.ifBlank { t("Camera {number}", "number" to names.size + 1) }, names)
      candidates += Candidate(session.api, scope, camera.address, names.last(), turns).also { it.look() }
    }
  } else Looking(candidates, onAdded)
}

@Composable
private fun Choosing(onConnect: (List<FoundCamera>) -> Unit) {
  val session = LocalSession.current
  val found = loaded("cameras/search") { session.api.searchCameras() }
  val typed = remember { mutableStateListOf<FoundCamera>() }
  var address by remember { mutableStateOf("") }
  fun added(camera: FoundCamera) = session.snapshot.cameras.filter { hostOf(it.source) == hostOf(camera.address) }

  // What a person ticked or not. Without that, it is every camera that is not there yet.
  val ticked = remember { mutableStateMapOf<FoundCamera, Boolean>() }
  val listed = found.value?.cameras.orEmpty() + typed
  val chosen = buildList {
    listed.filterTo(this) { ticked[it] ?: added(it).isEmpty() }
    if (address.isNotBlank()) add(FoundCamera(address.trim(), ""))
  }
  val connect = { if (chosen.isNotEmpty()) onConnect(chosen) }

  Group(t("On the network"), action = {
    if (!found.busy) QuietButton(t("Search again"), found::reload, icon = Icons.Refresh)
  }) {
    listed.forEach { camera ->
      val (host, there) = hostOf(camera.address) to added(camera)
      CheckLine(
        camera.name.ifEmpty { if (camera.address.startsWith("rtsp")) withoutLogin(camera.address) else host },
        camera in chosen,
        { ticked[camera] = it },
        detail = when {
          there.isNotEmpty() -> t("{address}, added as {names}", "address" to host, "names" to there.joinToString { it.name })
          else -> host.takeIf { camera.name.isNotEmpty() }
        },
      )
    }
    if (found.busy) Block {
      Row(horizontalArrangement = Arrangement.spacedBy(Space.m), verticalAlignment = Alignment.CenterVertically) {
        CircularProgressIndicator(Modifier.size(20.dp), strokeWidth = 2.dp)
        Quiet(t("Looking for cameras…"))
      }
    } else if (listed.isEmpty()) Block {
      Quiet(t("No cameras were found. Are they on, and on the same network as the computer of AI Detector? You can also fill in an address."))
    } else if (found.value?.complete == false) Block {
      Quiet(t("There may be more: part of the network could not be searched."))
    }
  }
  ProblemNote(found.problem)
  Section(t("Not in the list?")) {
    Field(
      t("Address"), address, { address = it }, example = "192.168.1.20", keyboard = KeyboardType.Uri, onDone = connect,
      help = t("Of the camera, or of its stream, which begins with rtsp://"),
    )
  }
  Buttons {
    MainButton(
      if (chosen.isEmpty()) t("Connect") else counted(chosen.size, "Connect {count} camera", "Connect {count} cameras"),
      connect, enabled = chosen.isNotEmpty(),
    )
    if (address.isNotBlank()) QuietButton(t("Add another address"), {
      typed += FoundCamera(address.trim(), "").also { ticked[it] = true }
      address = ""
    }, icon = Icons.Add)
  }
}

/** Asks once for the login of all that want one, as cameras often share it. One that has another
 *  asks again. */
@Composable
private fun LoginQuestion(asking: List<Candidate>, onLeave: () -> Unit) = Card {
  var login by remember { mutableStateOf(Login()) }
  val connect = {
    asking.forEach {
      it.login = login
      it.look()
    }
  }
  Inside {
    Text(
      if (asking.size == 1) t("What is the login of this camera?") else t("What is the login of these cameras?"),
      Modifier.semantics { heading() }, style = MaterialTheme.typography.titleMedium,
    )
    Quiet(asking.joinToString("\n") { "${it.otherwise} (${hostOf(it.address)})" })
    if (asking.any { it.login != Login() }) ProblemNote(asking.first().work.problem)
    else Quiet(t("It is the login of the camera itself, as in its own app."))
    LoginFields(login, { login = it }, connect)
    Buttons {
      SideButton(t("Connect"), connect, enabled = login.user.isNotBlank())
      QuietButton(t("Do not add"), onLeave)
    }
  }
}

/** Is this what it should show, and what is it called? */
@Composable
private fun Looking(candidates: MutableList<Candidate>, onAdded: () -> Unit) {
  val session = LocalSession.current
  val saving = rememberWork()
  val (asking, others) = candidates.partition { it.asks }
  val ready = others.filter { it.check != null }
  if (asking.isNotEmpty()) LoginQuestion(asking) { candidates -= asking.toSet() }
  if (others.isNotEmpty()) Quiet(t("Give each camera a name that tells you where it is."))
  others.forEach { candidate ->
    Card {
      Shown(candidate)
      Inside {
        val problem = candidate.work.problem
        if (problem != null) {
          ProblemNote(problem)
          Field(t("Address"), candidate.address, { candidate.address = it }, keyboard = KeyboardType.Uri, onDone = { candidate.look() })
        } else {
          Field(t("Name"), candidate.name, { candidate.name = it.take(80) }, example = candidate.otherwise)
          Channels(candidate)
        }
        Buttons {
          if (problem != null) SideButton(t("Try again"), { candidate.look() }, icon = Icons.Refresh)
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
            session.take(camera.save())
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
    if (other == null) LivePicture(camera, place, whole = true, marks = false) else Shown(other!!, place)
    Field(t("Name"), name, { name = it.take(80) })
    Group(t("Connection")) {
      val candidate = other
      if (candidate == null) Line(withoutLogin(camera.source), icon = Icons.Link) {
        QuietButton(t("Change"), {
          other = Candidate(session.api, scope, camera.onvif?.address ?: camera.source, camera.name).also { it.login = loginOf(camera.source) }
        })
      } else Block {
        Field(t("Address"), candidate.address, { candidate.address = it }, keyboard = KeyboardType.Uri)
        LoginFields(candidate.login, { candidate.login = it }) { candidate.look() }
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
            session.take(moved?.save(name, camera.id) ?: session.api.save(CameraChange(name.trim(), camera.source, camera.onvif), camera.id))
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
