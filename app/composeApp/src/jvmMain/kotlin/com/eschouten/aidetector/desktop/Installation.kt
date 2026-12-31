package com.eschouten.aidetector.desktop

import com.eschouten.aidetector.api.json
import java.io.File
import kotlinx.serialization.Serializable

enum class Os { Windows, Mac, Linux }

/** This copy of the app: what came with it, and where its data is. */
object Installation {
  val os: Os = System.getProperty("os.name").lowercase().let {
    if (it.startsWith("windows")) Os.Windows else if (it.startsWith("mac")) Os.Mac else Os.Linux
  }

  val home = File(System.getProperty("user.home"))

  /** The same folder as the server's own choice (aidetector.server.paths), and as before this app. */
  val data: File = System.getenv("AIDETECTOR_DATA_DIR")?.let(::File) ?: when (os) {
    Os.Windows -> File(System.getenv("LOCALAPPDATA") ?: "$home/AppData/Local", "AI Detector")
    Os.Mac -> File(home, "Library/Application Support/AI Detector")
    Os.Linux -> File(System.getenv("XDG_DATA_HOME") ?: "$home/.local/share", "ai-detector")
  }

  /** Nothing was set on this computer yet, also not by an earlier version. */
  val isNew get() = !File(data, "config.json").exists() && !File(data, "app.json").exists()

  /** The program that a person starts; none when it runs from a build. */
  val program: File? = System.getProperty("jpackage.app-path")?.let(::File)

  /** On a Mac, the app that this program is in, which is what the system opens. */
  val app: File? = program?.takeIf { os == Os.Mac }?.parentFile?.parentFile?.parentFile

  /** What the build put beside the program (distribution/build.py). */
  private val resources: File? = System.getProperty("compose.application.resources.dir")?.let(::File)

  /** How the server starts: the detector that came with this copy, or what AIDETECTOR_SERVER says. */
  val server: List<String> = System.getenv("AIDETECTOR_SERVER")?.split(' ')?.filter(String::isNotEmpty) ?: listOf(
    when (os) {
      Os.Windows -> "aidetector/aidetector.exe"
      Os.Mac -> "aidetector.app/Contents/MacOS/aidetector"
      Os.Linux -> "aidetector/aidetector"
    }.let { File(resources ?: File("."), it).path },
  )

  /** The app for browsers, which the server gives to phones. */
  val browserApp: File? = resources?.resolve("app-web")?.takeIf(File::isDirectory)

  /** The release that this copy is of, and where newer ones are announced. */
  @Serializable
  data class Release(val feed: String, val key: String, val channel: String, val build: String)

  val release: Release? = resources?.resolve("release.json")?.takeIf(File::isFile)?.let { json.decodeFromString(it.readText()) }

  /** What Velopack put beside the program when it installed this copy. */
  class Velopack(val updater: File, val version: String)

  val velopack: Velopack? = program?.parentFile?.let { beside ->
    val updater = if (os == Os.Windows) File(beside.parentFile, "Update.exe") else File(beside, "UpdateMac")
    val about = File(beside, "sq.version")
    if (os == Os.Linux || !updater.isFile || !about.isFile) return@let null
    Regex("<version>([^<]+)</version>").find(about.readText())?.let { Velopack(updater, it.groupValues[1]) }
  }
}
