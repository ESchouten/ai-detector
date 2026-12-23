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
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.api.Api
import com.eschouten.aidetector.api.DeviceAccess
import com.eschouten.aidetector.api.ServerAddress
import com.eschouten.aidetector.app.Session
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/**
 * The app for one server. [address] is where it answers: on the computer the server runs on, in
 * a browser the page's own; on a phone the one it was paired with, or none yet, when [paired]
 * keeps the address and key that pairing gives.
 */
@Composable
fun App(platform: Platform, address: ServerAddress?, paired: (ServerAddress?) -> Unit = {}) {
  CompositionLocalProvider(LocalPlatform provides platform) {
    AppTheme {
      Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
        if (address == null) WithWords(languageOf(platform.deviceLanguage)) { ConnectScreen(paired) }
        else Connected(address, paired)
      }
    }
  }
}

@Composable
private fun Connected(address: ServerAddress, paired: (ServerAddress?) -> Unit) {
  val platform = LocalPlatform.current
  val session = remember(address) { Session(Api(address)) }
  DisposableEffect(session) {
    session.start()
    onDispose { session.close() }
  }
  CompositionLocalProvider(LocalSession provides session) {
    val settings by session.settings.collectAsState()
    val language = session.language ?: platform.deviceLanguage
    WithWords(languageOf(language)) {
      val access by session.access.collectAsState()
      val settingsProblem by session.settingsProblem.collectAsState()
      val cameras by session.cameras.collectAsState()
      val known = access
      // Setup goes on until it starts monitoring, also once its second step saved detectors.
      var settingUp by remember(address) { mutableStateOf(false) }
      val needsSetup = settings != null && (cameras.isEmpty() || !hasDetectors(settings))
      LaunchedEffect(needsSetup) { if (needsSetup) settingUp = true }
      when {
        known == null -> Waiting()
        known.device == DeviceAccess.Unpaired -> PairScreen(address, paired)
        settingsProblem != null -> RecoveryScreen(settingsProblem!!)
        settings == null -> Waiting()
        settingUp || needsSetup -> SetupScreen { settingUp = false }
        else -> Shell()
      }
    }
  }
}

private fun hasDetectors(settings: kotlinx.serialization.json.JsonObject?): Boolean =
  (settings?.get("detectors") as? kotlinx.serialization.json.JsonObject)?.isNotEmpty() == true

/** Until the server answers: at first nothing, then that it is asked, and why it might not answer. */
@Composable
private fun Waiting() {
  val session = LocalSession.current
  val scope = rememberCoroutineScope()
  var long by remember { mutableStateOf(false) }
  LaunchedEffect(Unit) {
    delay(1500)
    long = true
    while (true) {
      delay(3000)
      session.refreshAccess()
    }
  }
  Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
    Column(Modifier.widthIn(max = 420.dp).padding(24.dp), horizontalAlignment = Alignment.CenterHorizontally,
      verticalArrangement = Arrangement.spacedBy(16.dp)) {
      CircularProgressIndicator()
      if (long) {
        Text(w("waiting.title", "Connecting to the detector…"), style = MaterialTheme.typography.titleMedium)
        Text(w("waiting.hint", "The detector's computer must be on, with AI Detector running, on the same network."),
          textAlign = TextAlign.Center, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Button(onClick = { scope.launch { session.refreshAccess() } }) { Text(w("common.try_again", "Try again")) }
      }
    }
  }
}
