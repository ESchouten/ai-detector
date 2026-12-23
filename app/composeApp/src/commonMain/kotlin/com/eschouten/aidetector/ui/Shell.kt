package com.eschouten.aidetector.ui

import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Pets
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.Videocam
import androidx.compose.material.icons.filled.VideoLibrary
import androidx.compose.material.icons.outlined.Pets
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material.icons.outlined.Videocam
import androidx.compose.material.icons.outlined.VideoLibrary
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.material3.adaptive.navigationsuite.NavigationSuiteScaffold
import androidx.compose.runtime.Composable
import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import com.eschouten.aidetector.api.Kind
import com.eschouten.aidetector.api.Recording
import com.eschouten.aidetector.api.kinds

/** Where the app is: one of its four parts, and what was opened in it. */
sealed interface Route {
  data object Live : Route
  data class Camera(val id: String) : Route
  data object Recordings : Route
  data class OneRecording(val recording: Recording) : Route
  data class Identities(val kind: String? = null) : Route
  data class Individual(val kind: String, val name: String) : Route
  data class Sighting(val kind: String, val id: String) : Route
  data object Settings : Route
  data object Cameras : Route
  data class CameraEdit(val id: String?) : Route
  data object Detectors : Route
  data class DetectorEdit(val id: String?) : Route
  data object Alerts : Route
  data object Connections : Route
  data object Agrigate : Route
  data object Devices : Route
  data object Storage : Route
  data object Backup : Route
  data object Logs : Route
  data object History : Route
  data object Language : Route
  data object Advanced : Route
  data object Heartbeat : Route
  data object Places : Route
  data object Recognition : Route
  data object Computer : Route
}

enum class Part(val root: Route) {
  Live(Route.Live), Recordings(Route.Recordings), Identities(Route.Identities()), Settings(Route.Settings)
}

/** A back stack for each part, so that going to another part and back finds it as it was. */
@Stable
class Navigator {
  var part by mutableStateOf(Part.Live)
    private set
  private val stacks = Part.entries.associateWith { mutableStateListOf(it.root) }

  val route: Route get() = stacks.getValue(part).last()

  fun open(route: Route) { stacks.getValue(part).add(route) }

  fun back(): Boolean {
    val stack = stacks.getValue(part)
    if (stack.size <= 1) return false
    stack.removeAt(stack.lastIndex)
    return true
  }

  fun go(to: Part) {
    if (to == part) stacks.getValue(to).let { while (it.size > 1) it.removeAt(it.lastIndex) }
    part = to
  }

  /** Opens a route in another part, such as a camera's recordings. */
  fun goOpen(to: Part, route: Route) {
    go(to)
    if (route != to.root) open(route)
  }
}

val LocalNavigator = staticCompositionLocalOf { Navigator() }

@Composable
fun Shell() {
  val navigator = remember { Navigator() }
  val kinds = rememberLoad(LocalSession.current.settings.value) { kinds() }
  val followed: List<Kind> = kinds.value.orEmpty().filter { it.followed }
  val parts = Part.entries.filter { it != Part.Identities || followed.isNotEmpty() }
  val labels = parts.associateWith { partLabel(it) }
  androidx.compose.runtime.CompositionLocalProvider(LocalNavigator provides navigator) {
    NavigationSuiteScaffold(
      navigationSuiteItems = {
        parts.forEach { part ->
          val (label, icons) = labels.getValue(part)
          item(
            selected = navigator.part == part,
            onClick = { navigator.go(part) },
            icon = { Icon(if (navigator.part == part) icons.first else icons.second, null) },
            label = { Text(label) },
          )
        }
      },
    ) {
      Column(Modifier.fillMaxSize()) {
        MonitoringBar()
        Screen(navigator.route)
      }
    }
  }
}

@Composable
private fun partLabel(part: Part): Pair<String, Pair<ImageVector, ImageVector>> = when (part) {
  Part.Live -> w("part.live", "Live") to (Icons.Filled.Videocam to Icons.Outlined.Videocam)
  Part.Recordings -> w("part.recordings", "Recordings") to (Icons.Filled.VideoLibrary to Icons.Outlined.VideoLibrary)
  Part.Identities -> w("part.identities", "Identities") to (Icons.Filled.Pets to Icons.Outlined.Pets)
  Part.Settings -> w("part.settings", "Settings") to (Icons.Filled.Settings to Icons.Outlined.Settings)
}

@Composable
private fun Screen(route: Route) {
  val navigator = LocalNavigator.current
  val back: () -> Unit = { navigator.back() }
  when (route) {
    Route.Live -> LiveScreen()
    is Route.Camera -> CameraScreen(route.id, back)
    Route.Recordings -> RecordingsScreen()
    is Route.OneRecording -> RecordingScreen(route.recording, back)
    is Route.Identities -> IdentitiesScreen(route.kind)
    is Route.Individual -> IndividualScreen(route.kind, route.name, back)
    is Route.Sighting -> SightingScreen(route.kind, route.id, back)
    Route.Settings -> SettingsScreen()
    Route.Cameras -> CamerasPage(back)
    is Route.CameraEdit -> CameraEditPage(route.id, back)
    Route.Detectors -> DetectorsPage(back)
    is Route.DetectorEdit -> DetectorEditPage(route.id, back)
    Route.Alerts -> AlertsPage(back)
    Route.Connections -> ConnectionsPage(back)
    Route.Agrigate -> AgrigatePage(back)
    Route.Devices -> DevicesPage(back)
    Route.Storage -> StoragePage(back)
    Route.Backup -> BackupPage(back)
    Route.Logs -> LogsPage(back)
    Route.History -> HistoryPage(back)
    Route.Language -> LanguagePage(back)
    Route.Advanced -> AdvancedPage(back)
    Route.Heartbeat -> HeartbeatPage(back)
    Route.Places -> PlacesPage(back)
    Route.Recognition -> RecognitionPage(back)
    Route.Computer -> LocalPlatform.current.computer?.let { ComputerPage(it, back) }
  }
}
