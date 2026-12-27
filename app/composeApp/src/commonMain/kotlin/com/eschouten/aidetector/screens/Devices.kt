// The phones and computers that may open AI Detector, and connecting another one.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.eschouten.aidetector.SettingsPage
import com.eschouten.aidetector.api.Access
import com.eschouten.aidetector.api.PairedDevice
import com.eschouten.aidetector.api.PairingCode
import com.eschouten.aidetector.api.Problem
import com.eschouten.aidetector.texts.duration
import com.eschouten.aidetector.texts.moment
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.Ask
import com.eschouten.aidetector.ui.Badge
import com.eschouten.aidetector.ui.Block
import com.eschouten.aidetector.ui.Group
import com.eschouten.aidetector.ui.HomeScreen
import com.eschouten.aidetector.ui.IconAction
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.Line
import com.eschouten.aidetector.ui.LocalPlatform
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.MainButton
import com.eschouten.aidetector.ui.Note
import com.eschouten.aidetector.ui.Page
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.ScanCode
import com.eschouten.aidetector.ui.Section
import com.eschouten.aidetector.ui.Show
import com.eschouten.aidetector.ui.SideButton
import com.eschouten.aidetector.ui.Space
import com.eschouten.aidetector.ui.Tone
import com.eschouten.aidetector.ui.even
import com.eschouten.aidetector.ui.loaded
import com.eschouten.aidetector.ui.rememberWork
import kotlin.time.Clock
import kotlin.time.Duration
import kotlin.time.Duration.Companion.seconds
import kotlin.time.Instant
import kotlinx.coroutines.delay

private fun at(seconds: Double) = Instant.fromEpochMilliseconds((seconds * 1000).toLong())

@Composable
fun DevicesPage() {
  val session = LocalSession.current
  val devices = loaded("devices") { session.api.devices() }
  var forgetting by remember { mutableStateOf<PairedDevice?>(null) }
  val work = rememberWork()
  Page(SettingsPage.Devices.title) {
    LocalPlatform.current.homeScreen?.let { HomeScreenNote(it) }
    if (session.access.device == Access.Device.Local) NewDevice(devices.value.orEmpty(), devices::reload)
    else Note(t("Other devices are connected on the computer of AI Detector itself: open this page there."))
    ProblemNote(work.problem)
    devices.Show { all ->
      Group(t("Connected"), if (all.isEmpty()) t("No other device yet.") else t("These devices can see and change everything here.")) {
        all.forEach { device ->
          Line(device.name.ifEmpty { t("A device") }, t("Connected since {time}", "time" to moment(at(device.paired))), Icons.Devices) {
            if (device.`this`) Badge(t("This device"), Tone.Good)
            IconAction(Icons.Delete, t("Remove"), { forgetting = device }, enabled = !work.busy)
          }
        }
      }
    }
  }
  forgetting?.let { device ->
    Ask(
      t("Remove {name}?", "name" to device.name.ifEmpty { t("A device") }), t("It can no longer open AI Detector, until it is connected again."), t("Remove"),
      onYes = {
        forgetting = null
        work.start {
          session.api.forget(device.id)
          devices.reload()
          if (device.`this`) session.retry()
        }
      },
      onNo = { forgetting = null },
    )
  }
}

/** A code for the next device, which it scans or fills in within five minutes. */
@Composable
private fun NewDevice(devices: List<PairedDevice>, onConnected: () -> Unit) {
  val api = LocalSession.current.api
  var code by remember { mutableStateOf<PairingCode?>(null) }
  val work = rememberWork()
  val make = { work.start { code = api.beginPairing() } }
  Section(t("Connect a phone or computer"), t("It has to be on the same network, such as the Wi-Fi at home.")) {
    ProblemNote(work.problem)
    val shown = code
    if (shown == null) MainButton(t("Show a code"), make, icon = Icons.Phone, busy = work.busy)
    else {
      val left by produceState(Duration.ZERO, shown) {
        while (true) {
          value = maxOf(at(shown.expires) - Clock.System.now(), Duration.ZERO)
          delay(1.seconds)
        }
      }
      val before = remember(shown) { devices.mapTo(mutableSetOf()) { it.id } }
      LaunchedEffect(shown) {
        while (true) {
          delay(2.seconds)
          val now = try {
            api.devices()
          } catch (_: Problem) {
            continue
          }
          if (now.any { it.id !in before }) {
            code = null
            onConnected()
          }
        }
      }
      Code(shown, left, make)
    }
  }
}

@Composable
private fun Code(code: PairingCode, left: Duration, onAgain: () -> Unit) = Group {
  Block {
    // A phone may not find a computer by its name, but it does by its number.
    val address = code.addresses.getOrElse(1) { code.addresses.first() }
    FlowRow(horizontalArrangement = Arrangement.spacedBy(Space.xl), verticalArrangement = Arrangement.spacedBy(Space.l)) {
      ScanCode("$address/$CONNECT${code.code}", t("Link that opens AI Detector on a phone"))
      Column(Modifier.widthIn(max = 320.dp), Arrangement.spacedBy(Space.s)) {
        Text(t("Scan this with the camera of the phone."), style = MaterialTheme.typography.titleSmall)
        Quiet(t("Or open one of these addresses in a browser, and fill in the code."))
        SelectionContainer {
          Column { code.addresses.forEach { Text(it, style = MaterialTheme.typography.bodyMedium) } }
        }
        Text(
          code.code.chunked(3).joinToString(" "),
          style = MaterialTheme.typography.displaySmall.even.copy(fontWeight = FontWeight.SemiBold, letterSpacing = 2.sp),
        )
        if (left > Duration.ZERO) Quiet(t("Valid for {time}, for one device.", "time" to duration(left)))
        else SideButton(t("Make a new code"), onAgain, icon = Icons.Refresh)
      }
    }
  }
}

@Composable
private fun HomeScreenNote(how: HomeScreen) = Note(
  when (how) {
    HomeScreen.Apple -> t("In Safari, tap Share and then Add to Home Screen.")
    HomeScreen.Android -> t("Open the menu of the browser (⋮) and tap Add to home screen.")
  },
  title = t("Open it like an app on this device"),
)
