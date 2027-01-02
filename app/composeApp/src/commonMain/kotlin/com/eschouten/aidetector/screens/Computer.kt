// The desktop app on its computer: opening by itself, and new versions of it.
package com.eschouten.aidetector.screens

import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import com.eschouten.aidetector.SettingsPage
import com.eschouten.aidetector.texts.percent
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.Block
import com.eschouten.aidetector.ui.Buttons
import com.eschouten.aidetector.ui.Group
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.Line
import com.eschouten.aidetector.ui.LocalPlatform
import com.eschouten.aidetector.ui.MainButton
import com.eschouten.aidetector.ui.Page
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.SideButton
import com.eschouten.aidetector.ui.SwitchLine
import com.eschouten.aidetector.ui.Tone
import com.eschouten.aidetector.ui.Updates

@Composable
fun ComputerPage() {
  val computer = LocalPlatform.current.computer ?: return GonePage(t("This is only available in the app on the computer of AI Detector."))
  Page(SettingsPage.Computer.title) {
    Group {
      SwitchLine(
        t("Open when you sign in"), computer.opensAtSignIn, computer::openAtSignIn,
        t("It watches from its icon beside the clock, without a window."), Icons.Computer,
      )
    }
    val updates = computer.updates
    if (updates == null) Group(t("New versions")) { Block { Quiet(t("They come with the updates of the system.")) } }
    else UpdateParts(updates)
  }
}

@Composable
private fun UpdateParts(updates: Updates) {
  LaunchedEffect(updates) { if (updates.state is Updates.State.Newest) updates.look() }
  Group(t("New versions")) {
    val state = updates.state
    Line(
      t("Version {version}", "version" to updates.version),
      when (state) {
        Updates.State.NotInstalled -> t("This copy was not installed, so it is not updated automatically.")
        Updates.State.Looking -> t("Looking for a newer version…")
        Updates.State.Newest -> t("This is the newest version.")
        Updates.State.AheadOfReleases -> t("This is a preview. Releases are older than this one.")
        is Updates.State.Found -> t("Version {version} is available.", "version" to state.version)
        is Updates.State.Downloading -> t("Downloading version {version}: {part}", "version" to state.version, "part" to percent(state.part.toDouble()))
        is Updates.State.Failed -> when (state.why) {
          Updates.Failure.Unreachable -> t("GitHub does not answer. Is this computer on the internet?")
          Updates.Failure.NotGenuine -> t("The update was not signed by the makers of AI Detector, so it is not installed.")
          Updates.Failure.NotInstalled -> t("The update could not be installed. Download it from GitHub.")
        }
      },
      Icons.Update,
      if (state is Updates.State.Failed) Tone.Bad else null,
    )
    if (state is Updates.State.Found) Block {
      Quiet(t("Watching stops for a minute."))
      Buttons { MainButton(t("Update now"), updates::install, icon = Icons.Update) }
    } else if (state is Updates.State.Newest || state is Updates.State.Failed || state is Updates.State.AheadOfReleases) Block {
      SideButton(t("Look again"), updates::look, icon = Icons.Refresh)
    }
    SwitchLine(t("Previews too"), updates.previews, updates::withPreviews, t("New features sooner, but less tested."))
  }
}
