package com.eschouten.aidetector.desktop

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import com.eschouten.aidetector.ui.Platform
import com.eschouten.aidetector.ui.Updates
import com.eschouten.aidetector.ui.Updates.Failure
import com.eschouten.aidetector.ui.Updates.State
import java.io.File
import java.io.IOException
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse.BodyHandler
import java.net.http.HttpResponse.BodyHandlers
import java.security.MessageDigest
import kotlin.io.path.createTempDirectory
import kotlin.system.exitProcess
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** New versions for Windows and the Mac. They come from the list that the release key signed, and
 *  only a package that is just as it says there is given to Velopack, which puts it in place once
 *  this app has quit, and starts it. */
class Updater(
  private val release: Installation.Release,
  private val installed: Installation.Velopack,
  private val platform: Platform,
  private val scope: CoroutineScope,
) : Updates {
  override val version = installed.version

  override var state by mutableStateOf<State>(State.Newest)
    private set

  /** Whoever installed a preview wants the next one too, until they say otherwise. */
  override var previews by mutableStateOf(platform.kept(PREVIEWS)?.toBoolean() ?: (release.channel == "preview"))
    private set

  private var found: Offered? = null
  private val http = HttpClient.newBuilder().followRedirects(HttpClient.Redirect.NORMAL).build()

  override fun withPreviews(on: Boolean) {
    previews = on
    platform.keep(PREVIEWS, on.toString())
    look()
  }

  override fun look() {
    scope.launch { check() }
  }

  /** Looks for a newer version, and says which it found. */
  suspend fun check(): String? {
    if (state is State.Looking || state is State.Downloading) return null
    state = State.Looking
    state = try {
      val list = withContext(Dispatchers.IO) { get("${release.feed.trimEnd('/')}/$LIST", BodyHandlers.ofString()) }
      val offered = offered(list, release.key, PURPOSE)
      found = offered?.newerThan(release.build, previews)
      when {
        offered == null -> State.Failed(Failure.NotGenuine)
        found != null -> State.Found(found!!.version)
        release.channel == "preview" && !previews -> State.AheadOfReleases
        else -> State.Newest
      }
    } catch (_: IOException) {
      State.Failed(Failure.Unreachable)
    }
    return (state as? State.Found)?.version
  }

  override fun install() {
    val wanted = found ?: return
    scope.launch(Dispatchers.IO) {
      state = State.Downloading(wanted.version, 0f)
      val file = createTempDirectory("ai-detector").resolve("update.nupkg").toFile()
      state = try {
        if (download(wanted, file)) {
          // It waits a minute at most for this app and its server to be gone.
          ProcessBuilder(installed.updater.path, "apply", "--waitPid", "${ProcessHandle.current().pid()}", "--package", file.path).start()
          exitProcess(0)
        }
        State.Failed(Failure.NotGenuine)
      } catch (_: IOException) {
        State.Failed(if (file.length() == wanted.size) Failure.NotInstalled else Failure.Unreachable)
      }
      file.parentFile.deleteRecursively()
    }
  }

  /** Whether what came in is what was signed. */
  private fun download(wanted: Offered, file: File): Boolean {
    val digest = MessageDigest.getInstance("SHA-256")
    get(wanted.url, BodyHandlers.ofInputStream()).use { from ->
      file.outputStream().use { to ->
        val part = ByteArray(1 shl 16)
        var done = 0L
        while (true) {
          val size = from.read(part)
          if (size < 0) break
          to.write(part, 0, size)
          digest.update(part, 0, size)
          done += size
          state = State.Downloading(wanted.version, (done.toFloat() / wanted.size).coerceAtMost(1f))
        }
      }
    }
    return digest.digest().toHexString().equals(wanted.sha256, ignoreCase = true)
  }

  private fun <T> get(url: String, body: BodyHandler<T>): T {
    val answer = http.send(HttpRequest.newBuilder(URI(url)).build(), body)
    if (answer.statusCode() != 200) throw IOException("$url answered ${answer.statusCode()}")
    return answer.body()
  }

  private companion object {
    const val PREVIEWS = "previews"
    val LIST = if (Installation.os == Os.Mac) "releases.osx.json" else "releases.win.json"
    val PURPOSE = if (Installation.os == Os.Mac) "AI Detector macOS updates v1\n" else "AI Detector Windows updates v1\n"
  }
}

/** A copy that was built and not installed. */
object NoUpdates : Updates {
  override val version = "0.0.0"
  override val state = State.NotInstalled
  override val previews = false
  override fun withPreviews(on: Boolean) {}
  override fun look() {}
  override fun install() {}
}
