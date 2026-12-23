package com.eschouten.aidetector.ui

import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.io.File

/**
 * Where this copy of the app is and what it is: the files the installer put beside it, the data
 * folder, and, when a release built it, which release it is. Velopack installs and updates it on
 * Windows and macOS; a .deb on Ubuntu.
 */
object Installation {
  enum class Os { Windows, Mac, Linux }

  val os: Os = System.getProperty("os.name").lowercase().let {
    when {
      it.startsWith("win") -> Os.Windows
      it.startsWith("mac") -> Os.Mac
      else -> Os.Linux
    }
  }

  private val home = File(System.getProperty("user.home"))

  /** As the detector finds it (aidetector.server.paths), and as 1.0 kept it. */
  val data: File = System.getenv("AIDETECTOR_DATA_DIR")?.let(::File) ?: when (os) {
    Os.Windows -> File(System.getenv("LOCALAPPDATA") ?: "$home/AppData/Local", "AI Detector")
    Os.Mac -> File(home, "Library/Application Support/AI Detector")
    Os.Linux -> File(System.getenv("XDG_DATA_HOME") ?: "$home/.local/share", "ai-detector")
  }

  /** What the build put among the app's resources: the detector, the app for browsers, release.json. */
  val resources: File? = System.getProperty("compose.application.resources.dir")?.let(::File)

  /** The program the installer starts: AI Detector.exe, the .app's executable or /opt/ai-detector/bin/ai-detector. */
  val executable: File? = System.getProperty("jpackage.app-path")?.let(::File)

  /** The .app on a Mac, which is what opens. */
  val macApp: File? = executable?.parentFile?.parentFile?.parentFile?.takeIf { it.name.endsWith(".app") }

  /** The frozen detector, which is also the server. */
  val detector: File = File(resources ?: File("."), "detector").let {
    when (os) {
      Os.Windows -> File(it, "aidetector.exe")
      Os.Mac -> File(it, "aidetector.app/Contents/MacOS/aidetector")
      Os.Linux -> File(it, "aidetector")
    }
  }

  /** Which release built this copy, for its updates (package.py writes it). */
  @Serializable
  data class Release(val feed: String, val key: String, val channel: String, val build: String)

  val release: Release? = resources?.resolve("release.json")?.takeIf { it.isFile }
    ?.let { runCatching { Json.decodeFromString<Release>(it.readText()) }.getOrNull() }

  /** Velopack's updater and the version it installed; null when Velopack did not install this copy. */
  class Velopack(val updater: File, val version: String)

  val velopack: Velopack? = run {
    val exe = executable ?: return@run null
    val (manifest, updater) = when (os) {
      // <root>/current/AI Detector.exe, <root>/current/sq.version, <root>/Update.exe
      Os.Windows -> File(exe.parentFile, "sq.version") to File(exe.parentFile.parentFile, "Update.exe")
      // AI Detector.app/Contents/MacOS/
      Os.Mac -> File(exe.parentFile, "sq.version") to File(exe.parentFile, "UpdateMac")
      Os.Linux -> return@run null
    }
    val version = manifest.takeIf { it.isFile }?.readText()
      ?.let { Regex("<version>([^<]+)</version>").find(it)?.groupValues?.get(1) }
    if (version != null && updater.isFile) Velopack(updater, version) else null
  }

  /** Velopack starts the app with one of these while installing, updating or removing it: it
   *  does what it must and returns at once. True when [args] was one. */
  fun hook(args: Array<String>): Boolean {
    val hook = args.firstOrNull()?.takeIf { it.startsWith("--veloapp-") } ?: return false
    if (hook == "--veloapp-uninstall") runCatching { SignIn.set(false) }
    return true
  }

  /** The first start of the app on this computer: no settings from before, also not from 1.0. */
  val firstStart: Boolean get() = !File(data, "config.json").exists() && !File(data, "app.json").exists()
}
