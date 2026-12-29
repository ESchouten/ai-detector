package com.eschouten.aidetector

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.repeatOnLifecycle
import coil3.compose.LocalPlatformContext
import com.eschouten.aidetector.api.Api
import com.eschouten.aidetector.api.Problem
import com.eschouten.aidetector.api.Server
import com.eschouten.aidetector.app.Session
import com.eschouten.aidetector.app.follow
import com.eschouten.aidetector.app.forgetAlerts
import com.eschouten.aidetector.app.found
import com.eschouten.aidetector.app.language
import com.eschouten.aidetector.app.reached
import com.eschouten.aidetector.app.server
import com.eschouten.aidetector.screens.ConnectPage
import com.eschouten.aidetector.screens.ReceivedPage
import com.eschouten.aidetector.screens.RecoveryPage
import com.eschouten.aidetector.screens.UnreachablePage
import com.eschouten.aidetector.texts.speak
import com.eschouten.aidetector.texts.spoken
import com.eschouten.aidetector.ui.LocalImages
import com.eschouten.aidetector.ui.LocalLook
import com.eschouten.aidetector.ui.LocalPlatform
import com.eschouten.aidetector.ui.LocalScope
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.Platform
import com.eschouten.aidetector.ui.Theme
import com.eschouten.aidetector.ui.Waiting
import com.eschouten.aidetector.ui.imageLoader
import com.eschouten.aidetector.ui.look
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.firstOrNull
import kotlinx.coroutines.launch

/** The app at an installation. A phone knows [none][server] at first, and asks where one is; it
 *  keeps what it hears through [onServer]. The [code] is one that somebody scanned. */
@Composable
fun App(platform: Platform, server: Server?, pages: Pages = rememberPages(), code: String = "", onServer: ((Server?) -> Unit)? = null) {
  val look = remember { mutableStateOf(platform.look) }
  Theme(look.value) {
    CompositionLocalProvider(
      LocalPlatform provides platform,
      LocalPages provides pages,
      LocalScope provides rememberCoroutineScope(),
      LocalLook provides look,
      LocalElsewhere provides onServer?.let { { it(null) } },
    ) {
      Box(Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background)) {
        if (server != null) key(server) { AppAt(server, code, onServer) }
        else if (onServer != null) {
          LaunchedEffect(Unit) { speak(platform.language ?: spoken(platform.languages)) }
          ConnectPage(null, code, asksWhere = true, onServer)
        }
      }
    }
  }
}

/** The app of a phone, which keeps where the installation is that it shows. */
@Composable
fun PhoneApp(platform: Platform) {
  var server by remember { mutableStateOf(platform.server) }
  App(platform, server) {
    if (it?.key != server?.key) platform.forgetAlerts()
    platform.server = it
    server = it
  }
}

@Composable
private fun AppAt(server: Server, code: String, onServer: ((Server?) -> Unit)?) {
  val platform = LocalPlatform.current
  val pages = LocalPages.current
  val session = remember { Session(Api(server, platform.languages.firstOrNull())) }
  val lifecycle = LocalLifecycleOwner.current.lifecycle
  var speaks by remember { mutableStateOf(false) }
  LaunchedEffect(Unit) {
    speak(platform.language ?: spoken(platform.languages))
    speaks = true
    // Out of sight, the app does not keep the cameras busy.
    lifecycle.repeatOnLifecycle(Lifecycle.State.STARTED) { session.run() }
  }
  // The computer can have got another address from its network than it had.
  if (onServer != null && !session.reachable) LaunchedEffect(Unit) {
    lifecycle.repeatOnLifecycle(Lifecycle.State.STARTED) { platform.found(server.key).firstOrNull()?.let(onServer) }
  }
  DisposableEffect(Unit) { onDispose { session.api.close() } }
  val open = session.state == Session.State.Open
  if (open && session.reachable) LaunchedEffect(Unit) {
    lifecycle.repeatOnLifecycle(Lifecycle.State.STARTED) {
      launch { platform.newerApp?.follow(session.access.version) }
      platform.reached(session)
    }
  }
  val context = LocalPlatformContext.current
  val images = remember { imageLoader(context, session.api, keeps = platform.computer == null) }
  CompositionLocalProvider(LocalSession provides session, LocalImages provides images) {
    val alert = platform.push?.run { inbox.all.find { it.alert.event == opened } }
    if (!speaks) Waiting()
    else if (alert != null) ReceivedPage(platform.push!!, alert)
    else when (val state = session.state) {
      Session.State.Opening -> {
        // Away from home it takes a while until it is sure that nobody answers.
        var long by remember { mutableStateOf(false) }
        LaunchedEffect(Unit) {
          delay(2.seconds)
          long = true
        }
        if (long && platform.push != null) UnreachablePage(Problem(Problem.NO_CONNECTION)) else Waiting()
      }
      Session.State.Unpaired -> ConnectPage(server.address, code, asksWhere = onServer != null) { paired ->
        if (onServer != null) onServer(paired) else session.retry()
      }
      is Session.State.Unreachable -> UnreachablePage(state.problem)
      is Session.State.Damaged -> RecoveryPage(state.problem)
      Session.State.Open -> {
        val language = session.snapshot.language
        var begun by remember { mutableStateOf(false) }
        LaunchedEffect(language) {
          speak(language)
          platform.language = language
        }
        LaunchedEffect(Unit) {
          if (session.snapshot.cameras.isEmpty()) pages.reset(Route.Setup(SetupStep.Cameras))
          begun = true
        }
        if (begun) Shell(pages)
      }
    }
  }
}
