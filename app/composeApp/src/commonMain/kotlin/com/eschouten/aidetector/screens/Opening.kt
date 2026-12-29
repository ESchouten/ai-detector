// What stands before the pages while there is no installation that can be opened.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.eschouten.aidetector.LocalElsewhere
import com.eschouten.aidetector.api.Api
import com.eschouten.aidetector.api.Problem
import com.eschouten.aidetector.api.Server
import com.eschouten.aidetector.app.found
import com.eschouten.aidetector.resources.Res
import com.eschouten.aidetector.resources.mark
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.texts.words
import com.eschouten.aidetector.ui.Buttons
import com.eschouten.aidetector.ui.Chips
import com.eschouten.aidetector.ui.Field
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.LocalPlatform
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.MainButton
import com.eschouten.aidetector.ui.Note
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.QuietButton
import com.eschouten.aidetector.ui.SideButton
import com.eschouten.aidetector.ui.Space
import com.eschouten.aidetector.ui.Tone
import com.eschouten.aidetector.ui.even
import com.eschouten.aidetector.ui.loaded
import com.eschouten.aidetector.ui.rememberWork
import kotlinx.coroutines.flow.runningFold
import org.jetbrains.compose.resources.painterResource

/** In the middle, below the mark of the app. */
@Composable
fun Alone(title: String, text: String, content: @Composable ColumnScope.() -> Unit) =
  Box(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).safeDrawingPadding().imePadding(), Alignment.Center) {
    Column(Modifier.widthIn(max = 440.dp).fillMaxWidth().padding(Space.xl), Arrangement.spacedBy(Space.xl)) {
      Image(painterResource(Res.drawable.mark), null, Modifier.size(48.dp).clip(MaterialTheme.shapes.medium))
      Column(verticalArrangement = Arrangement.spacedBy(Space.s)) {
        Text(title, Modifier.semantics { heading() }, style = MaterialTheme.typography.headlineMedium)
        Quiet(text)
      }
      content()
    }
  }

private const val DIGITS = 6

/** What stands before the code in the address that the computer shows to scan. */
const val CONNECT = "#connect="

/** Lets this device in with a code that the computer shows. A phone also has to know where that
 *  computer is: from scanning that code, because the computer says so on the network, or as the
 *  address it had when that did no longer let it in. */
@Composable
fun ConnectPage(known: String?, code: String, asksWhere: Boolean, onPaired: (Server) -> Unit) {
  val platform = LocalPlatform.current
  var where by remember { mutableStateOf(known.orEmpty().bare) }
  var typed by remember { mutableStateOf(code) }
  var name by remember { mutableStateOf(platform.deviceName) }
  val work = rememberWork()
  val ready = typed.length == DIGITS && (!asksWhere || where.isNotBlank())
  val found by remember {
    platform.found().runningFold(emptyList<String>()) { others, one -> (others + one.address.bare).distinct() }
  }.collectAsStateWithLifecycle(emptyList())
  LaunchedEffect(found) { if (where.isBlank()) where = found.firstOrNull().orEmpty() }
  suspend fun pair(address: String, code: String) {
    val key = Api(Server(address)).use { it.pair(code, name.trim()).key }
    onPaired(Server(address, key))
  }
  fun connect() = work.start { pair(if (asksWhere) where.trim().trimEnd('/').let { if ("://" in it) it else "http://$it" } else known!!, typed) }
  val scan = platform.scan
  val scanning = rememberWork()
  Alone(
    t("Connect to AI Detector"),
    if (code.isEmpty()) t("On its computer, open Settings, then Phones and computers. It shows a code there.")
    else t("The code is filled in."),
  ) {
    platform.homeScreen?.let { how ->
      val api = LocalSession.current.api
      loaded("version") { api.access().version }.value?.let { AppNote(how, it) }
    }
    if (scan != null) {
      MainButton(
        t("Scan the code"),
        {
          scanning.start {
            val read = scan()?.split("/$CONNECT") ?: return@start
            if (read.size == 2) pair(read.first(), read.last()) else throw Problem("pairing_wrong_code")
          }
        },
        Modifier.fillMaxWidth(), Icons.Devices, scanning.busy,
      )
      ProblemNote(scanning.problem)
      Quiet(t("Or fill it in:"))
    }
    Column(verticalArrangement = Arrangement.spacedBy(Space.m)) {
      if (asksWhere) {
        Field(
          t("Address"), where, { where = it }, help = if (where in found) t("Found on your network") else null, example = "aidetector.local", keyboard = KeyboardType.Uri,
        )
        val others = found - where
        if (others.isNotEmpty()) {
          Quiet(t("Also on your network:"))
          Chips { others.forEach { SideButton(it, { where = it }) } }
        }
      }
      Field(
        t("Code of six digits"),
        typed,
        { typed = it.filter(Char::isDigit).take(DIGITS) },
        keyboard = KeyboardType.Number,
        style = MaterialTheme.typography.headlineSmall.even,
      )
      Field(t("Name of this device"), name, { name = it.take(80) }, help = t("This is how you recognise it among the others."), onDone = { if (ready) connect() })
    }
    ProblemNote(work.problem)
    if (scan == null) MainButton(t("Connect"), ::connect, Modifier.fillMaxWidth(), busy = work.busy, enabled = ready)
    else SideButton(t("Connect"), ::connect, Modifier.fillMaxWidth(), enabled = ready && !work.busy)
  }
}

/** The address as people write it. */
private val String.bare get() = removePrefix("http://")

/** The server does not answer. It is tried again by itself. That is how it goes for a phone that is not
 *  at home, which shows the alerts that it got. */
@Composable
fun UnreachablePage(problem: Problem) {
  val session = LocalSession.current
  val elsewhere = LocalElsewhere.current
  val push = LocalPlatform.current.push?.takeIf { it.inbox.all.isNotEmpty() }
  Alone(
    if (push == null) t("AI Detector does not answer") else t("Alerts on this phone"),
    if (push == null) words(problem) else t("More shows on the network of AI Detector, such as the Wi-Fi at home. If you are there, see whether its computer is on."),
  ) {
    if (push != null) ReceivedList(push)
    Buttons {
      MainButton(t("Try again"), session::retry, icon = Icons.Refresh)
      if (elsewhere != null) QuietButton(t("Connect to another computer"), elsewhere)
    }
  }
}

/** The settings cannot be read, so nothing is watched until somebody puts them right. */
@Composable
fun RecoveryPage(problem: Problem) {
  val session = LocalSession.current
  val (api, platform) = session.api to LocalPlatform.current
  val recovery = loaded("recovery") { api.recovery() }.value
  val work = rememberWork()
  Alone(t("The settings cannot be read"), words(problem)) {
    if (recovery?.possible == false) Note(t("There are no earlier settings to go back to. Restore a backup, or ask for help with the diagnostics."), Tone.Warning)
    ProblemNote(work.problem)
    Column(Modifier.fillMaxWidth(), Arrangement.spacedBy(Space.s)) {
      if (recovery?.possible == true) MainButton(
        t("Go back to the last settings that worked"),
        {
          work.start {
            api.recover()
            session.retry()
          }
        },
        Modifier.fillMaxWidth(),
        Icons.Undo,
        work.busy,
      )
      SideButton(
        t("Restore a backup"),
        {
          work.start {
            platform.pick("zip", "json")?.let {
              api.restore(it)
              session.retry()
            }
          }
        },
        Modifier.fillMaxWidth(),
        Icons.Backup,
        work.busy,
      )
      QuietButton(t("Save the diagnostics"), { work.start { platform.save(api, api.diagnostics, "ai-detector-diagnostics.zip") } }, Modifier.fillMaxWidth(), Icons.Save)
    }
    Quiet(t("The current files are kept beside them. Recordings are kept."))
  }
}
