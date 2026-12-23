package com.eschouten.aidetector.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.painter.BitmapPainter
import androidx.compose.ui.unit.DpSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Notification
import androidx.compose.ui.window.Tray
import androidx.compose.ui.window.Window
import androidx.compose.ui.window.application
import androidx.compose.ui.window.rememberTrayState
import androidx.compose.ui.window.rememberWindowState
import com.eschouten.aidetector.api.Api
import com.eschouten.aidetector.api.ServerAddress
import com.eschouten.aidetector.api.runtime
import com.eschouten.aidetector.ui.resources.Res
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.jetbrains.compose.resources.ExperimentalResourceApi
import org.jetbrains.compose.resources.decodeToImageBitmap
import java.awt.Desktop
import java.awt.desktop.AppReopenedListener
import kotlin.system.exitProcess
import kotlin.time.Duration.Companion.hours
import kotlin.time.Duration.Companion.minutes
import kotlin.time.Duration.Companion.seconds

/**
 * The desktop app is the program people install: it starts the server on this computer (or uses
 * the one that runs), shows the app in a window, and stays in the tray when the window closes,
 * so the detector goes on watching. It opens at sign-in, keeps the computer awake while the
 * detector watches, and updates itself (Velopack) where the system does not.
 */
@OptIn(ExperimentalResourceApi::class)
fun main(args: Array<String>) {
  if (Installation.hook(args)) exitProcess(0)
  val data = Installation.data.apply { mkdirs() }
  if ("--quit" in args) exitProcess(if (SingleInstance.tell(data, SingleInstance.QUIT)) 0 else 1)
  if (!SingleInstance.claim(data)) exitProcess(0) // The one that runs was asked to show itself.
  if (Installation.executable != null) {
    // On at the first start; and once more when on, so that the entry names this copy, in the tray.
    if (Installation.firstStart || SignIn.isSet()) SignIn.set(true)
  }

  val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
  val server = LocalServer.fromEnvironment()
  scope.launch { server.keep() }
  // Signed out, or the package replaced on Ubuntu: the server finishes what it does first.
  Runtime.getRuntime().addShutdownHook(Thread { server.stop() })
  val updates = updates(server, scope)
  val platform = DesktopPlatform(DesktopComputer(updates))
  val shown = MutableStateFlow(SignIn.BACKGROUND !in args)
  SingleInstance.onShow { shown.value = true }
  if (Desktop.isDesktopSupported() && Desktop.getDesktop().isSupported(Desktop.Action.APP_EVENT_REOPENED)) {
    Desktop.getDesktop().addAppEventListener(AppReopenedListener { shown.value = true })
  }
  scope.launch { keepAwake(server) }

  application {
    val visible by shown.collectAsState()
    val serverState by server.state.collectAsState()
    val tray = rememberTrayState()
    val icon = remember { BitmapPainter(runBlocking { Res.readBytes("files/icon.png") }.decodeToImageBitmap()) }
    fun quit() {
      server.stop()
      exitApplication()
    }
    SingleInstance.onQuit(::quit)
    WithWords(languageOf(platform.deviceLanguage)) {
      val words = w
      var told by remember { mutableStateOf(false) }
      Tray(icon, tray, tooltip = "AI Detector", onAction = { shown.value = true }) {
        Item(words("tray.open", "Open AI Detector"), onClick = { shown.value = true })
        Separator()
        Item(words("tray.quit", "Quit AI Detector"), onClick = ::quit)
      }
      if (updates != null) LaunchedEffect(updates) {
        // Told once when a new version is found; the person installs it under Settings > This computer.
        delay(1.minutes)
        while (true) {
          updates.check()
          val found = updates.state.first { it !is UpdateState.Checking && it != UpdateState.Unchecked }
          if (found is UpdateState.Available) {
            tray.sendNotification(Notification(words("tray.update_title", "AI Detector {version} is ready", "version" to found.version),
              words("tray.update_text", "Install it under Settings, This computer.")))
            break
          }
          delay(12.hours)
        }
      }
      val state = rememberWindowState(size = DpSize(1280.dp, 840.dp))
      Window(onCloseRequest = {
        shown.value = false
        if (!told) tray.sendNotification(Notification("AI Detector", words("tray.still_watching", "AI Detector goes on watching. Open it again from here.")))
        told = true
      }, state = state, visible = visible, title = "AI Detector", icon = icon) {
        when (val now = serverState) {
          is LocalServer.State.Running -> App(platform, ServerAddress(now.address))
          else -> AppTheme { Starting(now, server::retry) }
        }
      }
    }
  }
}

/** The app's own updates: on Windows and macOS when Velopack installed it; none on Ubuntu, whose software updates bring them. */
private fun updates(server: LocalServer, scope: CoroutineScope): Updates? {
  if (Installation.os == Installation.Os.Linux) return null
  val release = Installation.release
  val velopack = Installation.velopack
  if (release == null || velopack == null) return NotInstalled
  val preferences = DesktopUpdates.Preferences(java.io.File(Installation.data, "desktop.json"), release.channel == "preview")
  return DesktopUpdates(release, velopack, preferences, scope, server::stop)
}

/** A build of one's own: it does not update itself. */
private object NotInstalled : Updates {
  override val version = "0.0.0"
  override val state = MutableStateFlow<UpdateState>(UpdateState.NotInstalled)
  override val includePreviews = MutableStateFlow(false)
  override fun includePreviews(on: Boolean) = Unit
  override fun check() = Unit
  override fun install() = Unit
}

/** Asks the server every half minute whether the detector watches, and keeps the computer awake while it does. */
private suspend fun keepAwake(server: LocalServer) {
  var api: Api? = null
  while (true) {
    val running = server.state.value as? LocalServer.State.Running
    if (running == null || api?.address?.url != running.address) {
      api?.close()
      api = running?.let { Api(ServerAddress(it.address)) }
    }
    Awake.watching(runCatching { api?.runtime()?.monitoring == true }.getOrDefault(false))
    delay(30.seconds)
  }
}

/** While the server starts, and what went wrong when it stopped. */
@Composable
private fun Starting(state: LocalServer.State, retry: () -> Unit) {
  Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
    Box(contentAlignment = Alignment.Center) {
      Column(Modifier.widthIn(max = 460.dp).padding(24.dp), horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(16.dp)) {
        if (state !is LocalServer.State.Stopped) {
          CircularProgressIndicator()
          Text(w("desktop.starting", "Starting AI Detector…"), style = MaterialTheme.typography.titleMedium)
        } else {
          var seconds by remember(state) { mutableStateOf(0L) }
          LaunchedEffect(state) {
            while (true) {
              seconds = state.retryAt?.let { -it.elapsedNow().inWholeSeconds }?.coerceAtLeast(0) ?: 0
              delay(1.seconds)
            }
          }
          Text(w("desktop.stopped", "AI Detector stopped"), style = MaterialTheme.typography.titleMedium)
          Text(state.why, color = MaterialTheme.colorScheme.onSurfaceVariant)
          Text(w.count("desktop.restarting", seconds.toInt(), "It starts again in {n} second.", "It starts again in {n} seconds."))
          Button(onClick = retry) { Text(w("desktop.start_now", "Start now")) }
        }
      }
    }
  }
}
