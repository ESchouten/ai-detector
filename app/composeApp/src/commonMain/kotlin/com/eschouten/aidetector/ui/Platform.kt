package com.eschouten.aidetector.ui

import androidx.compose.runtime.staticCompositionLocalOf
import com.eschouten.aidetector.api.Api
import com.eschouten.aidetector.app.Push
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.emptyFlow

/** What was set on this device alone, by its name. */
interface Memory {
  fun kept(name: String): String?
  fun keep(name: String, value: String?)
}

/** What the app does differently where it runs. */
interface Platform : Memory {
  /** What a person calls this device in a list of them. */
  val deviceName: String

  /** What a person set on this device, the most wanted first, such as `nl-NL`. */
  val languages: List<String>

  /** Opens a page, or the app it belongs to such as Telegram. */
  fun open(url: String)

  /** Saves a file of the server where the person says, or among the downloads. */
  suspend fun save(api: Api, url: String, name: String)

  /** The file that a person picks; none when they think better of it. */
  suspend fun pick(vararg extensions: String): ByteArray?

  fun copy(text: String)

  /** What the player opens for a clip of the server. It cannot show the key of a phone, so that
   *  gets a copy. */
  suspend fun playable(api: Api, url: String): String = url

  /** Reads the code that a computer shows to scan; none when a person thinks better of it. Without
   *  this, the camera of the device opens what is in the code in a browser. */
  val scan: (suspend () -> String?)? get() = null

  /** What says on the network that it is an AI Detector, as long as somebody listens. */
  val nearby: Flow<Nearby> get() = emptyFlow()

  /** What brings alerts to a phone wherever it is; none where only the server can be asked. */
  val push: Push? get() = null

  /** The newer version that a phone app without a store goes to; none elsewhere. */
  val newerApp: NewerApp? get() = null

  /** How this page gets among the apps of a phone; none where it already is, or cannot be. */
  val homeScreen: HomeScreen? get() = null

  /** The computer that the detector is on, which only the desktop app can change. */
  val computer: Computer? get() = null
}

val LocalPlatform = staticCompositionLocalOf<Platform> { error("No platform") }

/** Where an AI Detector says that it is. A computer can have an address on more networks, also on some
 *  that nobody else is on, such as those of Docker. */
class Nearby(val hosts: List<String>, val port: Int)

enum class HomeScreen { Apple, Android }

/** Brings the app of a phone to another version. */
interface NewerApp {
  /** A newer version is on this phone, and only has to be put in place. */
  val ready: Boolean

  /** Gets the app of this [version] from this address. Without internet nothing happens. */
  suspend fun fetch(version: String, address: String)

  /** Puts it in place, for which a person may have to say yes. The app closes for that. */
  suspend fun install()
}

/** The desktop app on its computer. */
interface Computer {
  /** Opens in the tray when a person signs in. */
  val opensAtSignIn: Boolean
  fun openAtSignIn(on: Boolean)

  /** None where the software updates of the system bring new versions. */
  val updates: Updates?
}

interface Updates {
  val version: String
  val state: State
  val previews: Boolean
  fun withPreviews(on: Boolean)
  fun look()

  /** Downloads the version that was found and starts it. */
  fun install()

  sealed interface State {
    /** A copy that was not installed, as while making it. */
    data object NotInstalled : State
    data object Looking : State
    data object Newest : State

    /** It is a preview, and no release is newer yet. */
    data object AheadOfReleases : State
    data class Found(val version: String) : State
    data class Downloading(val version: String, val part: Float) : State
    data class Failed(val why: Failure) : State
  }

  enum class Failure {
    Unreachable,

    /** It was not signed by the makers of AI Detector, or is not what they signed. */
    NotGenuine,
    NotInstalled,
  }
}
