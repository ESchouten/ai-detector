// The alerts that this phone got. It keeps them, to show them where the server does not answer.
package com.eschouten.aidetector.app

import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import com.eschouten.aidetector.api.Api
import com.eschouten.aidetector.api.Doing
import com.eschouten.aidetector.api.PhoneAlert
import com.eschouten.aidetector.api.PhoneClip
import com.eschouten.aidetector.api.PhoneMessage
import com.eschouten.aidetector.api.PhoneNotice
import com.eschouten.aidetector.api.Problem
import com.eschouten.aidetector.api.json
import kotlinx.io.buffered
import kotlinx.io.files.Path
import kotlinx.io.files.SystemFileSystem as files
import kotlinx.io.readByteArray
import kotlinx.serialization.Serializable
import kotlinx.serialization.SerializationException
import kotlinx.serialization.Transient

/** What this phone has of an event. */
@Serializable
data class Received(
  val alert: PhoneAlert,
  /** What a person here made of it. */
  val right: Boolean? = null,
  /** The server knows that. */
  val told: Boolean = false,
  /** Where its picture and its clip are on this phone, once they came. */
  @Transient val picture: String? = null,
  @Transient val clip: String? = null,
)

/** The newest so many are kept. */
private const val KEPT = 100

private const val NOTE = "note.json"
private const val PICTURE = "picture"
private const val CLIP = "clip.mp4"

/** Each event has a folder of its own in this [folder]. A phone that cannot show the pictures that come
 *  makes them of the clip, with [still]. */
@Stable
class Inbox(private val folder: Path, private val still: ((clip: String) -> ByteArray?)? = null) {
  /** The newest first. */
  var all by mutableStateOf(emptyList<Received>())
    private set

  init {
    files.createDirectories(folder)
    all = files.list(folder).filter { files.exists(Path(it, NOTE)) }
      .map { json.decodeFromString<Received>(read(Path(it, NOTE)).decodeToString()).withFiles() }.newestFirst()
  }

  private fun List<Received>.newestFirst() = sortedByDescending { it.alert.at }

  private fun file(event: String, name: String) = Path(folder, event, name)
  private fun Received.withFiles(): Received {
    fun present(name: String) = file(alert.event, name).takeIf(files::exists)?.toString()
    return copy(picture = present(PICTURE), clip = present(CLIP))
  }

  /** Keeps what a message brings, and gives what it is about; null when this version does not know
   *  that. The parts of a clip come in any order, and can come before what they are of. */
  fun take(message: ByteArray): PhoneMessage? {
    val end = message.indexOf('\n'.code.toByte())
    val about = try {
      json.decodeFromString<PhoneMessage>(message.decodeToString(0, end))
    } catch (_: SerializationException) {
      return null
    }
    val content = message.copyOfRange(end + 1, message.size)
    when (about) {
      is PhoneAlert -> {
        if (content.isNotEmpty() && still == null) write(file(about.event, PICTURE), content)
        keep(all.find { it.alert.event == about.event }?.copy(alert = about) ?: Received(about))
        clear()
      }
      is PhoneClip -> if (!files.exists(file(about.event, CLIP))) {
        write(file(about.event, "part-${about.part}"), content)
        join(about)
      }
      is PhoneNotice -> {}
    }
    return about
  }

  /** Makes a clip of its parts, once they are all here. */
  private fun join(clip: PhoneClip) {
    val parts = List(clip.parts) { file(clip.event, "part-$it") }
    if (!parts.all(files::exists)) return
    val whole = file(clip.event, CLIP)
    write(whole, parts.map(::read).reduce(ByteArray::plus))
    parts.forEach(files::delete)
    still?.invoke(whole.toString())?.let { write(file(clip.event, PICTURE), it) }
    all = all.map { if (it.alert.event == clip.event) it.withFiles() else it }
  }

  private fun keep(received: Received) {
    write(file(received.alert.event, NOTE), json.encodeToString(received).encodeToByteArray())
    all = (all.filter { it.alert.event != received.alert.event } + received.withFiles()).newestFirst()
  }

  /** Forgets what is old, and parts of a clip that nothing else came of. */
  private fun clear() {
    all = all.take(KEPT)
    val kept = all.mapTo(mutableSetOf()) { it.alert.event }
    files.list(folder).filter { it.name !in kept }.forEach { gone ->
      files.list(gone).forEach(files::delete)
      files.delete(gone)
    }
  }

  /** What a person makes of an alert, which goes for all that is about the same. */
  fun judge(alert: PhoneAlert, right: Boolean) =
    all.filter { it.alert.matter == alert.matter }.forEach { keep(it.copy(right = right, told = false)) }

  /** Tells the server what a person here made of the alerts, once it answers. */
  suspend fun tell(api: Api) = all.filter { it.right != null && !it.told }.forEach { judged ->
    val recording = try {
      api.recordingOf(judged.alert.event)
    } catch (problem: Problem) {
      if (problem.code != Problem.RECORDING_GONE) throw problem
      // Or it is not saved yet.
      return@forEach
    }
    api.say(Doing(listOf(recording.id), if (judged.right == true) Doing.What.Right else Doing.What.Wrong))
    keep(judged.copy(told = true))
  }

  private fun read(path: Path): ByteArray = files.source(path).buffered().use { it.readByteArray() }

  /** As a whole or not at all, also when the phone goes out meanwhile. */
  private fun write(path: Path, content: ByteArray) {
    val beside = path.parent!!
    files.createDirectories(beside)
    val new = Path(beside, "new")
    files.sink(new).buffered().use { it.write(content) }
    files.atomicMove(new, path)
  }
}
