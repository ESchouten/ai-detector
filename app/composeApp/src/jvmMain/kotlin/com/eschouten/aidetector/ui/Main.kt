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
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.painter.BitmapPainter
import androidx.compose.ui.unit.DpSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Tray
import androidx.compose.ui.window.Window
import androidx.compose.ui.window.application
import androidx.compose.ui.window.rememberWindowState
import com.eschouten.aidetector.api.ServerAddress
import com.eschouten.aidetector.ui.resources.Res
import org.jetbrains.compose.resources.decodeToImageBitmap
import org.jetbrains.compose.resources.ExperimentalResourceApi
import kotlin.system.exitProcess

/**
 * The desktop app: it starts the server on this computer (or uses the one that runs), shows the
 * app in a window, and stays in the tray when the window closes, so the detector keeps watching.
 */
@OptIn(ExperimentalResourceApi::class)
fun main() {
  val server = LocalServer.fromEnvironment()
  val platform = DesktopPlatform()
  if (!SingleInstance.claim(server.data)) {
    // Another window of this app runs: it was asked to show itself.
    exitProcess(0)
  }
  application {
    var visible by remember { mutableStateOf(true) }
    var address by remember { mutableStateOf<ServerAddress?>(null) }
    var failure by remember { mutableStateOf<String?>(null) }
    var round by remember { mutableStateOf(0) }
    LaunchedEffect(round) {
      failure = null
      address = null
      try {
        address = ServerAddress(server.start())
      } catch (error: LocalServer.NotStarted) {
        failure = error.message
      }
    }
    SingleInstance.onShow { visible = true }
    val icon = remember { BitmapPainter(kotlinx.coroutines.runBlocking { Res.readBytes("files/icon.png") }.decodeToImageBitmap()) }
    fun quit() {
      server.stop()
      exitApplication()
    }
    Tray(icon, tooltip = "AI Detector", onAction = { visible = true }) {
      Item("Open AI Detector", onClick = { visible = true })
      Separator()
      Item("Quit AI Detector", onClick = ::quit)
    }
    val state = rememberWindowState(size = DpSize(1280.dp, 840.dp))
    Window(onCloseRequest = { visible = false }, state = state, visible = visible, title = "AI Detector", icon = icon) {
      val known = address
      when {
        known != null -> App(platform, known)
        else -> AppTheme { Starting(failure) { round++ } }
      }
    }
  }
}

/** While the server starts, and what went wrong when it did not. */
@Composable
private fun Starting(failure: String?, retry: () -> Unit) {
  Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
    Box(contentAlignment = Alignment.Center) {
      Column(Modifier.widthIn(max = 460.dp).padding(24.dp), horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(16.dp)) {
        if (failure == null) {
          CircularProgressIndicator()
          Text("Starting AI Detector…", style = MaterialTheme.typography.titleMedium)
        } else {
          Text("AI Detector did not start", style = MaterialTheme.typography.titleMedium)
          Text(failure, color = MaterialTheme.colorScheme.onSurfaceVariant)
          Button(onClick = retry) { Text("Try again") }
        }
      }
    }
  }
}
