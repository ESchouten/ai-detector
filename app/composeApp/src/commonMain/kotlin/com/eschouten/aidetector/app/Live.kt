package com.eschouten.aidetector.app

import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.Stable
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.graphics.ImageBitmap
import com.eschouten.aidetector.api.Cleared
import com.eschouten.aidetector.api.LiveBox
import com.eschouten.aidetector.api.LiveFrame
import com.eschouten.aidetector.api.LiveImage
import com.eschouten.aidetector.api.LiveMessage
import com.eschouten.aidetector.api.Looking
import com.eschouten.aidetector.api.Problem
import com.eschouten.aidetector.api.Told
import com.eschouten.aidetector.api.json
import io.ktor.websocket.Frame
import io.ktor.websocket.WebSocketSession
import io.ktor.websocket.close
import io.ktor.websocket.readBytes
import io.ktor.websocket.readText
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** What the cameras show and what is found on them, for those that are on the screen. */
@Stable
class Live {
  /** The newest picture of a camera, or that it shows nothing. */
  data class Picture(val image: ImageBitmap?)

  private val looking = mutableStateMapOf<Need, Int>()
  private val pictures = mutableStateMapOf<String, Picture>()
  private val found = mutableStateMapOf<Pair<String, String>, LiveFrame>()

  /** What a part of the screen shows of a camera: its pictures, or what is found on it. */
  private data class Need(val camera: String, val frames: Boolean)

  /** Asks for the pictures of a camera, and with [frames] for what is found, while this is shown. */
  @Composable
  fun Look(camera: String, frames: Boolean = false, pictures: Boolean = true) {
    if (pictures) Wants(Need(camera, frames = false))
    if (frames) Wants(Need(camera, frames = true))
  }

  @Composable
  private fun Wants(need: Need) = DisposableEffect(need) {
    looking[need] = (looking[need] ?: 0) + 1
    onDispose {
      val left = (looking[need] ?: 1) - 1
      if (left > 0) looking[need] = left else looking.remove(need)
    }
  }

  /** Null until the first one comes. */
  fun picture(camera: String): Picture? = pictures[camera]

  /** What each detector found on a camera. */
  fun frames(camera: String): List<LiveFrame> = found.values.filter { it.camera == camera }

  /** Somebody with a name, on a camera that shows it now. */
  data class Sight(val camera: String, val image: LiveImage, val box: LiveBox)

  /** On which cameras somebody is, first the one that shows it largest. */
  fun seen(kind: String, name: String): List<Sight> = found.values
    .flatMap { frame -> frame.boxes.map { Sight(frame.camera, frame.image, it) } }
    .filter { it.box.identity?.kind == kind && it.box.identity.name == name }
    .sortedByDescending { (_, image, box) -> (box.x2 - box.x1).toDouble() / image.width * (box.y2 - box.y1) / image.height }

  private fun forget(camera: String) {
    found.keys.filter { it.first == camera }.forEach(found::remove)
  }

  /** Goes on until the connection ends, and tells the rest of what is said. */
  suspend fun follow(socket: WebSocketSession, tell: suspend (Told) -> Unit) = coroutineScope {
    val asking = launch {
      snapshotFlow { looking.keys.toSet() }.collect { needs ->
        val (frames, images) = needs.partition { it.frames }.toList().map { some -> some.map { it.camera }.toSet() }
        // A camera that the next page shows too goes on there without a gap.
        pictures.keys.retainAll(images)
        found.keys.retainAll { it.first in frames }
        socket.send(Frame.Text(json.encodeToString(Looking(images, frames))))
      }
    }
    val ending = mutableMapOf<Pair<String, String>, Job>()
    // They can come faster than this device shows them. Then only the newest of a camera counts.
    val newest = LinkedHashMap<String, ByteArray>()
    val came = Channel<Unit>(Channel.CONFLATED)
    val showing = launch {
      for (some in came) while (newest.isNotEmpty()) newest.keys.first().let { show(it, newest.remove(it)!!) }
    }
    try {
      for (frame in socket.incoming) {
        when (frame) {
          is Frame.Binary -> {
            // The camera's ID, a line feed and a JPEG, which is empty when it shows nothing.
            val message = frame.readBytes()
            val end = message.indexOf('\n'.code.toByte())
            newest[message.decodeToString(0, end)] = message.copyOfRange(end + 1, message.size)
            came.send(Unit)
          }
          is Frame.Text -> when (val told = message(frame.readText())) {
            null -> {}
            is Cleared -> forget(told.camera)
            is LiveFrame -> {
              val of = told.camera to told.detector
              if (Need(told.camera, frames = true) in looking) found[of] = told
              ending.remove(of)?.cancel()
              ending[of] = launch {
                delay(told.validFor.seconds)
                found.remove(of)
              }
            }
            is Told -> tell(told)
          }
          else -> {}
        }
      }
    } catch (stopped: CancellationException) {
      throw stopped
    } catch (failed: Exception) {
      throw Problem(Problem.NO_CONNECTION, cause = failed)
    } finally {
      asking.cancel()
      showing.cancel()
      ending.values.forEach(Job::cancel)
      found.clear()
      pictures.clear()
      socket.close()
    }
  }

  private suspend fun show(camera: String, jpeg: ByteArray) {
    val image = withContext(Dispatchers.Default) { runCatching { decoded(jpeg) }.getOrNull() }
    val old = if (Need(camera, frames = false) in looking) pictures.put(camera, Picture(image))?.image else image
    old?.free()
  }

  private fun message(text: String): LiveMessage? = runCatching { json.decodeFromString<LiveMessage>(text) }.getOrNull()
}
