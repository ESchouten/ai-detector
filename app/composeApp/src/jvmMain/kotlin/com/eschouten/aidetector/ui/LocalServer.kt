package com.eschouten.aidetector.ui

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.io.File
import java.net.HttpURLConnection
import java.net.URI
import kotlin.time.Duration.Companion.seconds
import kotlin.time.TimeSource

/**
 * The server on this computer: the one that runs already, as its server.json in the data folder
 * says, or one this app starts and stops again when it quits.
 */
class LocalServer(val data: File, private val command: List<String>) {
  class NotStarted(message: String) : Exception(message)

  @Serializable
  private data class Noted(val port: Int, val pid: Long)

  private var process: Process? = null

  /** Its address once it answers. */
  suspend fun start(): String = withContext(Dispatchers.IO) {
    running()?.let { return@withContext it }
    val log = File(data, "logs").apply { mkdirs() }.resolve("desktop-server.log")
    val started = try {
      ProcessBuilder(command + "--serve").redirectErrorStream(true).redirectOutput(ProcessBuilder.Redirect.appendTo(log)).start()
    } catch (error: java.io.IOException) {
      throw NotStarted("${command.first()} could not be started: ${error.message}")
    }
    process = started
    val since = TimeSource.Monotonic.markNow()
    while (since.elapsedNow() < 60.seconds) {
      if (!started.isAlive) throw NotStarted("It stopped at once. What it wrote is in ${log.path}.")
      running()?.let { return@withContext it }
      delay(250)
    }
    throw NotStarted("It does not answer. What it wrote is in ${log.path}.")
  }

  fun stop() {
    process?.let { started ->
      started.destroy()
      if (!started.waitFor(15, java.util.concurrent.TimeUnit.SECONDS)) started.destroyForcibly()
    }
  }

  private fun running(): String? {
    val file = File(data, "server.json")
    val noted = runCatching { Json.decodeFromString<Noted>(file.readText()) }.getOrNull() ?: return null
    if (ProcessHandle.of(noted.pid).map { it.isAlive }.orElse(false) != true) return null
    val address = "http://127.0.0.1:${noted.port}"
    val answers = runCatching {
      val connection = URI("$address/api/v1/access").toURL().openConnection() as HttpURLConnection
      connection.connectTimeout = 1000
      connection.readTimeout = 2000
      connection.responseCode == 200
    }.getOrDefault(false)
    return address.takeIf { answers }
  }

  companion object {
    /** As the detector finds its data folder; the server program bundled beside the app, or
     *  `AIDETECTOR_SERVER` (such as `uv run aidetector` in a checkout). */
    fun fromEnvironment(): LocalServer {
      val home = File(System.getProperty("user.home"))
      val os = System.getProperty("os.name").lowercase()
      val data = System.getenv("AIDETECTOR_DATA_DIR")?.let(::File) ?: when {
        "win" in os -> File(System.getenv("LOCALAPPDATA") ?: "$home/AppData/Local", "AI Detector")
        "mac" in os -> File(home, "Library/Application Support/AI Detector")
        else -> File(System.getenv("XDG_DATA_HOME") ?: "$home/.local/share", "ai-detector")
      }
      val command = System.getenv("AIDETECTOR_SERVER")?.split(' ')?.filter { it.isNotEmpty() }
        ?: listOf(bundled(if ("win" in os) "aidetector.exe" else "aidetector").path)
      return LocalServer(data.apply { mkdirs() }, command)
    }

    /** The installers put the detector in the app's resources. */
    private fun bundled(name: String): File =
      System.getProperty("compose.application.resources.dir")?.let { File(it, "detector/$name") } ?: File(name)
  }
}
