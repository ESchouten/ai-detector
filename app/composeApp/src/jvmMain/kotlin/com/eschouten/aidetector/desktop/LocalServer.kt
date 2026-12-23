package com.eschouten.aidetector.desktop

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import com.eschouten.aidetector.api.json
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.future.await
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import kotlinx.serialization.Serializable
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URI
import java.util.concurrent.TimeUnit
import kotlin.time.Clock
import kotlin.time.Duration.Companion.minutes
import kotlin.time.Duration.Companion.seconds
import kotlin.time.Instant
import kotlin.time.TimeSource

/** The server on this computer: one that runs already, or one that this app starts, starts again
 *  when it stops by itself, and stops when the app quits. */
class LocalServer(private val data: File, private val command: List<String>, private val browserApp: File? = null) {
  sealed interface State {
    data object Starting : State
    data class Running(val address: String) : State

    /** It stopped by itself, and is started again soon. */
    data class Stopped(val why: Why, val again: Instant) : State
  }

  enum class Why {
    Unstartable,

    /** Other programs have every port that it may listen on. */
    NoPort,
    Other,
  }

  var state by mutableStateOf<State>(State.Starting)
    private set

  /** What it wrote since this app started. */
  val log = File(data, "logs/server-start.log")

  private var process: Process? = null

  @Volatile
  private var quitting = false
  private val now = Channel<Unit>(Channel.CONFLATED)

  /** Keeps a server running for as long as the app does. */
  suspend fun keep() = withContext(Dispatchers.IO) {
    log.parentFile.mkdirs()
    log.delete()
    var failures = 0
    while (!quitting) {
      val there = answering()
      if (there != null) {
        state = State.Running(there)
        while (answering() != null) delay(5.seconds)
        continue
      }
      val started = TimeSource.Monotonic.markNow()
      val why = run()
      if (quitting) break
      if (started.elapsedNow() > GOOD_RUN) failures = 0
      val wait = WAITS[minOf(failures++, WAITS.lastIndex)]
      state = State.Stopped(why, Clock.System.now() + wait)
      withTimeoutOrNull(wait) { now.receive() }
      state = State.Starting
    }
  }

  /** Does not wait to start it again. */
  fun startNow() {
    now.trySend(Unit)
  }

  /** Starts it, and says why it stopped once it has. */
  private suspend fun run(): Why {
    val server = try {
      ProcessBuilder(command + listOf("--serve", "--attached")).apply {
        environment()["AIDETECTOR_DATA_DIR"] = data.path
        browserApp?.let { environment()["AIDETECTOR_APP"] = it.path }
        redirectErrorStream(true)
        redirectOutput(ProcessBuilder.Redirect.appendTo(log))
      }.start()
    } catch (_: IOException) {
      return Why.Unstartable
    }
    process = server
    if (quitting) stop()
    while (server.isAlive) {
      val there = answering()
      if (there != null) {
        state = State.Running(there)
        break
      }
      delay(250)
    }
    return if (server.onExit().await().exitValue() == NO_PORT) Why.NoPort else Why.Other
  }

  /** Stops the server that this app started, after what it is doing. */
  fun stop() {
    quitting = true
    val server = process ?: return
    runCatching { server.outputStream.use { it.write("quit\n".toByteArray()) } }
    if (!server.waitFor(40, TimeUnit.SECONDS)) server.destroyForcibly().waitFor(10, TimeUnit.SECONDS)
  }

  @Serializable
  private data class Noted(val port: Int, val pid: Long)

  /** Where a server of this folder answers. */
  private fun answering(): String? {
    val noted = runCatching { json.decodeFromString<Noted>(File(data, "server.json").readText()) }.getOrNull() ?: return null
    if (!ProcessHandle.of(noted.pid).map(ProcessHandle::isAlive).orElse(false)) return null
    val address = "http://127.0.0.1:${noted.port}"
    return address.takeIf {
      runCatching {
        val connection = URI("$address/api/v1/access").toURL().openConnection() as HttpURLConnection
        connection.connectTimeout = 1000
        connection.readTimeout = 5000
        connection.responseCode == 200
      }.getOrDefault(false)
    }
  }

  private companion object {
    /** How long it waits after the first failure, the second, and so on. */
    val WAITS = listOf(2.seconds, 4.seconds, 8.seconds, 16.seconds, 30.seconds)

    /** After such a run, a failure counts as the first. */
    val GOOD_RUN = 10.minutes

    /** The server's CANNOT_LISTEN. */
    const val NO_PORT = 3
  }
}
