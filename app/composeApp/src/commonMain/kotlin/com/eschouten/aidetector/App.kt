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
import com.eschouten.aidetector.api.Server
import com.eschouten.aidetector.app.Session
import com.eschouten.aidetector.screens.CameraPage
import com.eschouten.aidetector.screens.ConnectPage
import com.eschouten.aidetector.screens.DaysPage
import com.eschouten.aidetector.screens.EditPage
import com.eschouten.aidetector.screens.IndividualPage
import com.eschouten.aidetector.screens.IndividualsPage
import com.eschouten.aidetector.screens.LivePage
import com.eschouten.aidetector.screens.RecordingPage
import com.eschouten.aidetector.screens.RecordingsPage
import com.eschouten.aidetector.screens.RecoveryPage
import com.eschouten.aidetector.screens.SettingPage
import com.eschouten.aidetector.screens.SettingsList
import com.eschouten.aidetector.screens.SetupPage
import com.eschouten.aidetector.screens.UnreachablePage
import com.eschouten.aidetector.texts.speak
import com.eschouten.aidetector.texts.spoken
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.Empty
import com.eschouten.aidetector.ui.Icons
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
          LaunchedEffect(Unit) { speak(spoken(platform.languages)) }
          ConnectPage(null, code, asksWhere = true, onServer)
        }
      }
    }
  }
}

/** The app of a phone, which keeps where the installation is that it shows. */
@Composable
fun PhoneApp(platform: Platform) {
  var server by remember { mutableStateOf(platform.kept("address")?.let { Server(it, platform.kept("key")) }) }
  App(platform, server) {
    platform.keep("address", it?.address)
    platform.keep("key", it?.key)
    server = it
  }
}

@Composable
private fun AppAt(server: Server, code: String, onServer: ((Server?) -> Unit)?) {
  val platform = LocalPlatform.current
  val pages = LocalPages.current
  val session = remember { Session(Api(server, platform.languages.firstOrNull())) }
  val lifecycle = LocalLifecycleOwner.current.lifecycle
  LaunchedEffect(Unit) {
    speak(spoken(platform.languages))
    // Out of sight, the app does not keep the cameras busy.
    lifecycle.repeatOnLifecycle(Lifecycle.State.STARTED) { session.run() }
  }
  DisposableEffect(Unit) { onDispose { session.api.close() } }
  val context = LocalPlatformContext.current
  val images = remember { imageLoader(context, session.api, keeps = platform.computer == null) }
  CompositionLocalProvider(LocalSession provides session, LocalImages provides images) {
    when (val state = session.state) {
      Session.State.Opening -> Waiting()
      Session.State.Unpaired -> ConnectPage(server.address, code, asksWhere = onServer != null) { paired ->
        if (onServer != null) onServer(paired) else session.retry()
      }
      is Session.State.Unreachable -> UnreachablePage(state.problem)
      is Session.State.Damaged -> RecoveryPage(state.problem)
      Session.State.Open -> {
        val language = session.snapshot.language
        LaunchedEffect(language) { speak(language) }
        LaunchedEffect(Unit) { if (session.snapshot.cameras.isEmpty()) pages.reset(Route.Setup(SetupStep.Cameras)) }
        Shell(pages)
      }
    }
  }
}

@Composable
internal fun Show(route: Route, onMonitoring: () -> Unit) = when (route) {
  Route.Live -> LivePage(onMonitoring)
  Route.Days -> DaysPage()
  is Route.OneCamera -> CameraPage(route.camera)
  is Route.Recordings -> RecordingsPage(route.filter)
  is Route.OneRecording -> RecordingPage(route.id)
  is Route.Individuals -> IndividualsPage(route.kind)
  is Route.OneIndividual -> IndividualPage(route.kind, route.name)
  Route.Settings -> SettingsList()
  is Route.Setting -> SettingPage(route.page)
  is Route.Edit -> EditPage(route.what, route.id)
  is Route.Setup -> SetupPage(route.step)
}

/** What stands beside a list while nothing in it is chosen. */
@Composable
internal fun Unchosen(list: Route.Main) = when (list) {
  is Route.Recordings -> Empty(Icons.Recordings, t("Choose a recording"), t("Its clip and pictures show here."))
  is Route.Individuals -> Empty(Icons.Names, t("Choose {a}", "a" to LocalSession.current.snapshot.kind(list.kind)?.a.orEmpty()), t("What is known shows here."))
  Route.Settings -> SettingPage(SettingsPage.entries.first())
  Route.Live -> {}
}
