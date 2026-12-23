package com.eschouten.aidetector.ui

import androidx.compose.runtime.staticCompositionLocalOf
import com.eschouten.aidetector.api.Api

/** What the app does differently where it runs. */
interface Platform {
  /** Where the app runs, which decides where its server is. */
  val place: Place

  /** The language the device asks for, such as `nl-NL`. */
  val deviceLanguage: String

  /** Opens a link in the browser or the app it is for, such as ntfy's or Telegram's. */
  fun open(url: String)

  /** Saves what the API gives at [url] as a file the person chooses or finds in their downloads. */
  suspend fun download(api: Api, url: String, name: String)

  /** A file the person picks, such as a backup to restore; null when they pick none. */
  suspend fun pickFile(): Picked?

  /** What the video player opens for a video of the API: its address, or where it was saved here
   *  when the player cannot show who asks. */
  suspend fun playable(api: Api, url: String): String = url

  /** The computer the app runs on, where the app sets things of its own: the desktop app only. */
  val computer: Computer? get() = null
}

enum class Place {
  /** The computer the server runs on: the app started it. */
  Computer,
  /** A browser, which the server served the app to. */
  Browser,
  /** A phone or tablet, paired with a server elsewhere. */
  Phone,
}

class Picked(val name: String, val bytes: ByteArray)

val LocalPlatform = staticCompositionLocalOf<Platform> { error("No platform") }
