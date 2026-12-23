package com.eschouten.aidetector.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.Button
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.flow.StateFlow

/** What the app sets on the computer the server runs on: only the desktop app has this. */
interface Computer {
  /** Whether the app opens, in the tray, when the person signs in. */
  val openAtLogin: StateFlow<Boolean>
  fun openAtLogin(on: Boolean)

  /** The app's own updates; null where the system's software updates bring them (Ubuntu). */
  val updates: Updates?
}

interface Updates {
  /** The version that runs. */
  val version: String
  val state: StateFlow<UpdateState>
  val includePreviews: StateFlow<Boolean>
  fun includePreviews(on: Boolean)
  fun check()
  /** Downloads the update, checks it against what the release signed, and restarts into it. */
  fun install()
}

sealed interface UpdateState {
  /** Not installed (a build of one's own): nothing to update. */
  data object NotInstalled : UpdateState
  data object Unchecked : UpdateState
  data object Checking : UpdateState
  data object UpToDate : UpdateState
  /** A preview runs and previews are no longer wanted: it runs on until a release is newer. */
  data object WaitingForRelease : UpdateState
  data class Available(val version: String) : UpdateState
  data class Downloading(val version: String, val fraction: Float?) : UpdateState
  data class Failed(val why: UpdateFailure) : UpdateState
}

enum class UpdateFailure {
  /** The releases could not be reached. */
  Unreachable,
  /** What was found was not signed by AI Detector's release key, or the download differs from it. */
  NotGenuine,
  /** The update could not be put in place. */
  NotApplied,
}

/** Settings > This computer: opening at sign-in and updates. */
@Composable
fun ComputerPage(computer: Computer, back: () -> Unit) {
  val openAtLogin by computer.openAtLogin.collectAsState()
  Page(w("computer.title", "This computer"), back) {
    Section {
      SettingSwitch(w("computer.login", "Open at sign-in"),
        w("computer.login_text", "AI Detector starts in the tray when you sign in, and goes on watching where it left off."),
        openAtLogin, computer::openAtLogin)
    }
    val updates = computer.updates
    Section(w("computer.updates", "Updates")) {
      if (updates == null) {
        Text(w("computer.updates_system", "New versions come with this computer's software updates."),
          color = MaterialTheme.colorScheme.onSurfaceVariant)
      } else {
        UpdatesPart(updates)
      }
    }
  }
}

@Composable
private fun UpdatesPart(updates: Updates) {
  val state by updates.state.collectAsState()
  val previews by updates.includePreviews.collectAsState()
  Text(w("computer.version", "This is version {version}.", "version" to updates.version))
  when (val now = state) {
    UpdateState.NotInstalled -> Text(w("computer.not_installed", "This copy was not installed, so it does not update itself."),
      color = MaterialTheme.colorScheme.onSurfaceVariant)
    UpdateState.Unchecked -> Unit
    UpdateState.Checking -> LinearProgressIndicator(Modifier.fillMaxWidth())
    UpdateState.UpToDate -> Text(w("computer.up_to_date", "This is the newest version."))
    UpdateState.WaitingForRelease -> Text(w("computer.waiting", "No release is newer than this preview yet. It goes on running until one is."))
    is UpdateState.Available -> Note(w("computer.available", "Version {version} is ready to install. The detector stops for a moment and then goes on by itself.",
      "version" to now.version))
    is UpdateState.Downloading -> {
      Text(w("computer.downloading", "Downloading version {version}…", "version" to now.version))
      val fraction = now.fraction
      if (fraction == null) LinearProgressIndicator(Modifier.fillMaxWidth())
      else LinearProgressIndicator({ fraction }, Modifier.fillMaxWidth())
    }
    is UpdateState.Failed -> Note(when (now.why) {
      UpdateFailure.Unreachable -> w("computer.unreachable", "The releases could not be reached. Is this computer online?")
      UpdateFailure.NotGenuine -> w("computer.not_genuine", "What was downloaded was not signed by AI Detector, so it was not installed.")
      UpdateFailure.NotApplied -> w("computer.not_applied", "The update could not be put in place. The logs folder says why.")
    }, warning = true)
  }
  if (state != UpdateState.NotInstalled) {
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
      val available = state as? UpdateState.Available
      if (available != null) Button(onClick = updates::install) {
        Text(w("computer.install", "Install version {version}", "version" to available.version))
      }
      OutlinedButton(onClick = updates::check, enabled = state != UpdateState.Checking && state !is UpdateState.Downloading) {
        Text(w("computer.check", "Look for updates"))
      }
    }
    SettingSwitch(w("computer.previews", "Previews too"),
      w("computer.previews_text", "Try new versions before they are released. Turned off, a preview waits for the next release."),
      previews, updates::includePreviews)
  }
}
