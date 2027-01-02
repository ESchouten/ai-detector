package com.eschouten.aidetector.desktop

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.DpSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.ApplicationScope
import androidx.compose.ui.window.Notification
import androidx.compose.ui.window.Tray
import androidx.compose.ui.window.TrayState
import androidx.compose.ui.window.Window
import androidx.compose.ui.window.WindowPlacement
import androidx.compose.ui.window.WindowState
import androidx.compose.ui.window.application
import androidx.compose.ui.window.isTraySupported
import androidx.compose.ui.window.rememberTrayState
import androidx.compose.ui.window.rememberWindowState
import com.eschouten.aidetector.App
import com.eschouten.aidetector.Pages
import com.eschouten.aidetector.api.Server
import com.eschouten.aidetector.rememberPages
import com.eschouten.aidetector.resources.Res
import com.eschouten.aidetector.resources.mark
import com.eschouten.aidetector.screens.Alone
import com.eschouten.aidetector.texts.counted
import com.eschouten.aidetector.texts.speak
import com.eschouten.aidetector.texts.spoken
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.Buttons
import com.eschouten.aidetector.ui.MainButton
import com.eschouten.aidetector.ui.QuietButton
import com.eschouten.aidetector.ui.Theme
import com.eschouten.aidetector.ui.look
import java.awt.Desktop
import java.awt.Dimension
import java.awt.GraphicsEnvironment
import java.awt.desktop.AppReopenedListener
import kotlin.system.exitProcess
import kotlin.time.Clock
import kotlin.time.Duration.Companion.hours
import kotlin.time.Duration.Companion.minutes
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import org.jetbrains.compose.resources.painterResource

/** The app that people install on the computer of AI Detector. It keeps the server running, with
 *  or without its window, and shows the same app as phones and browsers do.
 *
 *  `--background` starts it without its window, and `--quit` stops the one that runs. */
fun main(args: Array<String>) {
  // Velopack starts it like this around an update, and when it is removed.
  if (args.firstOrNull()?.startsWith("--veloapp-") == true) {
    if (args[0] == "--veloapp-uninstall") SignIn.set(false)
    return
  }
  val isNew = Installation.isNew
  Installation.data.mkdirs()
  val one = OneApp(Installation.data)
  val background = SignIn.BACKGROUND in args
  when {
    "--quit" in args -> exitProcess(if (one.ask(OneApp.Ask.Quit)) 0 else 1)
    one.ask(if (background) OneApp.Ask.Nothing else OneApp.Ask.Show) -> return
  }
  // An entry of version 2.0 and before, or of a copy that was elsewhere, has to become one of this
  // copy. One that is only tried, with a folder of its own, leaves it alone.
  if (System.getenv("AIDETECTOR_DATA_DIR") == null && (isNew || SignIn.isOn)) SignIn.set(true)

  val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
  val server = LocalServer(Installation.data, Installation.server, Installation.browserApp)
  scope.launch { server.keep() }
  // However this app ends, also when the person signs out, the server finishes what it does.
  Runtime.getRuntime().addShutdownHook(Thread(server::stop))
  val computer = ThisComputer(scope)
  val showing = Showing(!background)
  one.listen { if (it == OneApp.Ask.Show) showing.ask() else if (it == OneApp.Ask.Quit) exitProcess(0) }

  // The bar of the window goes with the look of the Mac.
  System.setProperty("apple.awt.application.appearance", "system")
  if (Desktop.isDesktopSupported() && Desktop.getDesktop().isSupported(Desktop.Action.APP_EVENT_REOPENED)) {
    Desktop.getDesktop().addAppEventListener(AppReopenedListener { showing.ask() })
  }
  application {
    // It goes on without a window, also where there is no icon beside the clock.
    LaunchedEffect(Unit) { awaitCancellation() }
    LaunchedEffect(Unit) { speak(spoken(computer.languages)) }
    val tray = rememberTrayState()
    if (isTraySupported) Tray(painterResource(Res.drawable.mark), tray, "AI Detector", onAction = showing::ask) {
      Item(t("Open AI Detector"), onClick = showing::ask)
      Separator()
      Item(t("Quit AI Detector"), onClick = ::exitApplication)
    }
    computer.updater?.let { LaunchedEffect(Unit) { tellOfUpdates(it, tray) } }
    // The page that was open, and how large the window was, stay while it is closed.
    val pages = rememberPages()
    val window = rememberWindowState(size = computer.windowSize())
    if (showing.shown) MainWindow(computer, server, pages, window, showing.asked) {
      showing.shown = false
      if (isTraySupported && computer.kept(TOLD) == null) {
        tray.sendNotification(Notification(t("AI Detector keeps watching"), t("Open it again from here.")))
        computer.keep(TOLD, "yes")
      }
    }
  }
}

private class Showing(shown: Boolean) {
  var shown by mutableStateOf(shown)

  /** How often somebody asked for the window, which then comes before the others. */
  var asked by mutableIntStateOf(0)
    private set

  fun ask() {
    shown = true
    asked++
  }
}

/** Looks for a new version twice a day, and tells of each once. */
private suspend fun tellOfUpdates(updater: Updater, tray: TrayState) {
  var told: String? = null
  delay(1.minutes)
  while (true) {
    val version = updater.check()
    if (version != null && version != told) {
      tray.sendNotification(Notification(t("Version {version} is available.", "version" to version), t("Install it in the settings, under This computer.")))
      told = version
    }
    delay(12.hours)
  }
}

private const val TOLD = "told-that-it-goes-on"
private const val SIZE = "window"

/** As it was last time, on a screen that may be smaller now. */
private fun ThisComputer.windowSize(): DpSize {
  val (width, height) = kept(SIZE)?.split('x')?.map(String::toInt) ?: listOf(1280, 840)
  val screen = GraphicsEnvironment.getLocalGraphicsEnvironment().maximumWindowBounds
  return DpSize(minOf(width, screen.width).dp, minOf(height, screen.height).dp)
}

@Composable
private fun ApplicationScope.MainWindow(
  computer: ThisComputer,
  server: LocalServer,
  pages: Pages,
  state: WindowState,
  asked: Int,
  onClose: () -> Unit,
) {
  // Without an icon beside the clock, somebody has to know that it goes on.
  var closing by remember { mutableStateOf(false) }
  Window({ if (isTraySupported) onClose() else closing = true }, state, title = "AI Detector", icon = painterResource(Res.drawable.mark)) {
    LaunchedEffect(asked) {
      state.isMinimized = false
      window.toFront()
    }
    DisposableEffect(Unit) {
      window.minimumSize = Dimension(360, 480)
      onDispose {
        if (state.placement == WindowPlacement.Floating) computer.keep(SIZE, state.size.run { "${width.value.toInt()}x${height.value.toInt()}" })
      }
    }
    val running = server.state as? LocalServer.State.Running
    if (running != null) App(computer, remember(running.address) { Server(running.address) }, pages)
    else Theme(computer.look) { NotRunning(server) }
    if (closing) Theme(computer.look) {
      AlertDialog(
        onDismissRequest = { closing = false },
        text = { Text(t("Keep watching without the window? You can open AI Detector again from the applications.")) },
        confirmButton = { MainButton(t("Keep watching"), onClose) },
        dismissButton = { QuietButton(t("Quit AI Detector"), ::exitApplication) },
      )
    }
  }
}

/** While the server starts, and when it stopped by itself. */
@Composable
private fun NotRunning(server: LocalServer) = Box(Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background)) {
  when (val state = server.state) {
    is LocalServer.State.Stopped -> Alone(
      t("AI Detector stopped"),
      when (state.why) {
        LocalServer.Why.Unstartable -> t("A part of the app cannot be started. Install AI Detector again.")
        LocalServer.Why.NoPort -> t("Other programs use all the ports that AI Detector may use. Quit those, or restart this computer.")
        LocalServer.Why.Other -> t("The output is in {file}.", "file" to server.log)
      },
    ) {
      val seconds by produceState(0, state) {
        while (true) {
          value = (state.again - Clock.System.now()).inWholeSeconds.toInt().coerceAtLeast(0)
          delay(1.seconds)
        }
      }
      Text(counted(seconds, "It starts again in {count} second.", "It starts again in {count} seconds."))
      Buttons { MainButton(t("Start it now"), server::startNow) }
    }
    else -> Alone(t("AI Detector starts"), t("The first time takes a little longer.")) { CircularProgressIndicator() }
  }
}
