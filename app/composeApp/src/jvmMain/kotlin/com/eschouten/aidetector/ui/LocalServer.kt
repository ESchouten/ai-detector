package com.eschouten.aidetector.ui

import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.future.await
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URI
import java.util.concurrent.TimeUnit
import kotlin.time.Duration
import kotlin.time.Duration.Companion.minutes
import kotlin.time.Duration.Companion.seconds
import kotlin.time.TimeSource

/**
 * The server on this computer: one that runs already, as its server.json in the data folder says,
 * or one this app starts, starts again when it stops by itself, and stops when the app quits.
 */
class LocalServer(val data: File, private val command: List<String>, private val environment: Map<String, String> = emptyMap()) {
  sealed interface State {
    data object Starting : State
    data class Running(val address: String) : State
    /** It stopped or did not start; it is started again at [retryAt] or when asked. */
    data class Stopped(val why: String, val retryAt: TimeSource.Monotonic.ValueTimeMark?) : State
  }

  @Serializable
  private data class Noted(val port: Int, val pid: Long)

  private val _state = MutableStateFlow<State>(State.Starting)
  val state: StateFlow<State> = _state

  @Volatile private var process: Process? = null
  @Volatile private var stopping = false
  private var retryNow = CompletableDeferred<Unit>()

  private val log get() = File(data, "logs").apply { mkdirs() }.resolve("desktop-server.log")

  /** Runs until the app quits: keeps a server running and [state] saying where it answers. */
  suspend fun keep() = withContext(Dispatchers.IO) {
    var failures = 0
    while (isActive && !stopping) {
      val other = running()
      if (other != null) {
        // One that runs already, such as one started from a checkout.
        _state.value = State.Running(other)
        while (isActive && running() != null) delay(5.seconds)
        continue
      }
      val since = TimeSource.Monotonic.markNow()
      val why = runOnce()
      if (stopping) break
      if (since.elapsedNow() > RESET) failures = 0
      val pause = BACKOFF[minOf(failures, BACKOFF.lastIndex)]
      failures++
      _state.value = State.Stopped(why, TimeSource.Monotonic.markNow() + pause)
      withTimeoutOrNull(pause) { retryNow.await() }
      retryNow = CompletableDeferred()
      _state.value = State.Starting
    }
  }

  /** Starts it again now instead of waiting. */
  fun retry() {
    retryNow.complete(Unit)
  }

  /** Starts the server and waits until it stops; why it did. */
  private suspend fun runOnce(): String {
    val started = try {
      ProcessBuilder(command + listOf("--serve", "--attached"))
        .apply { environment().putAll(environment) }
        .redirectErrorStream(true).redirectOutput(ProcessBuilder.Redirect.appendTo(log)).start()
    } catch (error: IOException) {
      return "${command.first()} could not be started: ${error.message}"
    }
    process = started
    val since = TimeSource.Monotonic.markNow()
    while (started.isAlive && since.elapsedNow() < 60.seconds) {
      running()?.let { _state.value = State.Running(it); break }
      delay(250)
    }
    if (started.isAlive && _state.value !is State.Running) {
      started.destroy()
      return "It did not answer. What it wrote is in ${log.path}."
    }
    started.onExit().await()
    process = null
    return "It stopped (${started.exitValue()}). What it wrote is in ${log.path}."
  }

  /** Stops the server this app started, as it asks: it finishes what it was doing first. */
  fun stop() {
    stopping = true
    retryNow.complete(Unit)
    val started = process ?: return
    runCatching { started.outputStream.run { write("quit\n".toByteArray()); flush() } }
    if (started.waitFor(40, TimeUnit.SECONDS)) return
    started.destroy()
    if (!started.waitFor(10, TimeUnit.SECONDS)) started.destroyForcibly()
  }

  private fun running(): String? {
    val file = File(data, "server.json")
    val noted = runCatching { Json.decodeFromString<Noted>(file.readText()) }.getOrNull() ?: return null
    if (!ProcessHandle.of(noted.pid).map { it.isAlive }.orElse(false)) return null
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
    /** The pauses before starting it again after it stopped by itself, longer each time. */
    private val BACKOFF: List<Duration> = listOf(2, 4, 8, 16, 30).map { it.seconds }
    /** After running this long, a stop counts as the first again. */
    private val RESET = 10.minutes

    /** The server program bundled with the app, or `AIDETECTOR_SERVER` (such as `uv run aidetector`
     *  in a checkout); its data folder as the detector finds it, told to it to be sure. */
    fun fromEnvironment(): LocalServer {
      val data = Installation.data.apply { mkdirs() }
      val command = System.getenv("AIDETECTOR_SERVER")?.split(' ')?.filter { it.isNotEmpty() }
        ?: listOf(Installation.detector.path)
      val app = Installation.resources?.resolve("app-web")?.takeIf { it.isDirectory }
      return LocalServer(data, command, buildMap {
        put("AIDETECTOR_DATA_DIR", data.path)
        app?.let { put("AIDETECTOR_APP", it.path) }
      })
    }
  }
}
