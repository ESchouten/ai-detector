// How watching goes, and what the cameras show.
package com.eschouten.aidetector.api

import kotlin.time.Instant
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.JsonPrimitive

/** What went wrong: a code, which `texts/Problems.kt` puts into words, and what its words need. */
@Serializable
data class Trouble(val code: String, val params: Map<String, JsonPrimitive> = emptyMap())

@Serializable
data class Status(
  val state: State,
  /** Switched on, also while it cannot start. */
  val on: Boolean,
  val trouble: Trouble? = null,
  /** It failed five times or more in a row. */
  val failing: Boolean = false,
  @SerialName("again_at") val againAt: Instant? = null,
  val preparing: Preparing? = null,
  /** What detection goes on without, such as acceleration or a newer driver. */
  val notice: String? = null,
  val cameras: List<CameraStatus> = emptyList(),
  val undelivered: List<Undelivered> = emptyList(),
  @SerialName("out_of_reach") val outOfReach: List<OutOfReach> = emptyList(),
  /** What runs the model of each detector. */
  val engines: Map<String, String> = emptyMap(),
  /** The bytes left for recordings, when that is almost nothing. */
  @SerialName("storage_low") val storageLow: Long? = null,
) {
  @Serializable
  enum class State {
    @SerialName("paused") Paused,
    @SerialName("preparing") Preparing,
    @SerialName("connecting") Connecting,
    @SerialName("watching") Watching,
    @SerialName("degraded") Degraded,
    @SerialName("stopping") Stopping,
    @SerialName("failed") Failed,
  }

  fun camera(id: String) = cameras.find { it.id == id }

  companion object {
    /** The one notice that a person can do something about. */
    const val OLD_DRIVER = "nvidia_driver_old"
  }
}

@Serializable
data class Preparing(val step: String, val detector: String? = null)

@Serializable
data class CameraStatus(
  val id: String,
  val state: State,
  val seen: Instant? = null,
  /** How large its picture is, such as 640 × 360. */
  val picture: String? = null,
  /** Why it is offline. */
  val offline: String? = null,
  val behind: Behind? = null,
  /** The detectors whose recordings of it could not be saved. */
  @SerialName("not_recording") val notRecording: List<String> = emptyList(),
) {
  @Serializable
  enum class State {
    @SerialName("unwatched") Unwatched,
    @SerialName("connecting") Connecting,
    @SerialName("watched") Watched,
    @SerialName("offline") Offline,
  }
}

/** A detector that does not keep up, perhaps because it waits for an AI or an alert. */
@Serializable
data class Behind(val detector: String, val waiting: Boolean)

@Serializable
data class Undelivered(val detector: String, val to: String)

/** What tells who individuals are, and has not been there for a while: Agrigate, or by its [name] what
 *  that has it from itself. When [refused], it is there but does not accept the login. */
@Serializable
data class OutOfReach(val name: String?, val refused: Boolean)

/** Another text when that part changed. */
@Serializable
data class Revisions(val settings: String, val recordings: String, val individuals: String)

// ---- live -------------------------------------------------------------------------------

/** What the app looks at: the cameras whose pictures it shows, and of which what was found. */
@Serializable
data class Looking(val pictures: Set<String>, val frames: Set<String>)

@Serializable
sealed interface LiveMessage

/** What is said to every app, whatever it looks at. */
@Serializable
sealed interface Told : LiveMessage

@Serializable
@SerialName("status")
data class StatusTold(val status: Status) : Told

@Serializable
@SerialName("changed")
data class RevisionsTold(val revisions: Revisions) : Told

/** What was seen on a camera no longer holds. */
@Serializable
@SerialName("cleared")
data class Cleared(val camera: String) : LiveMessage

/** What a detector found in the newest picture of a camera. */
@Serializable
@SerialName("frame")
data class LiveFrame(
  val camera: String,
  val detector: String,
  /** For how many seconds it holds when nothing newer comes. */
  @SerialName("valid_for") val validFor: Double,
  val image: LiveImage,
  val boxes: List<LiveBox>,
) : LiveMessage

@Serializable
data class LiveImage(val width: Int, val height: Int)

/** Something that was found, in pixels of the picture. */
@Serializable
data class LiveBox(
  val x1: Int,
  val y1: Int,
  val x2: Int,
  val y2: Int,
  val label: String?,
  val confidence: Double?,
  @SerialName("track_id") val track: Int?,
  val outline: List<Point>,
  val identity: LiveIdentity?,
) {
  /** The detector follows it to tell who it is. Anything else is only somewhere. */
  val followed get() = identity != null || outline.size > 2
}

/** Somebody whose pictures are kept as a sighting. */
interface Seen {
  val sighting: String
  val name: String?
  /** Whom it resembles, likeliest first. */
  val candidates: List<Candidate>

  /** Its name, or while it has none the names of those it resembles. */
  val names: List<String> get() = name?.let(::listOf) ?: candidates.map { it.name }

  /** `412`, or `412 / 233?` when that is a guess; nothing before there is one. */
  val label: String? get() = names.takeIf { it.isNotEmpty() }?.joinToString(" / ", postfix = if (name == null) "?" else "")
}

@Serializable
data class LiveIdentity(
  val kind: String,
  override val sighting: String,
  override val name: String?,
  override val candidates: List<Candidate>,
) : Seen

/** A named individual that it resembles. */
@Serializable
data class Candidate(val name: String, val score: Double)

// ---- the last days of a camera ----------------------------------------------------------

@Serializable
data class History(val since: Instant, val until: Instant, val cameras: Map<String, CameraHistory>)

@Serializable
data class CameraHistory(val watched: List<Stretch>, val recordings: List<Moment>)

@Serializable
data class Stretch(val since: Instant, val until: Instant, val state: State) {
  @Serializable
  enum class State {
    @SerialName("watched") Watched,
    @SerialName("connecting") Connecting,
    @SerialName("offline") Offline,
    /** A person switched monitoring off. */
    @SerialName("paused") Paused,
    /** It did not run. */
    @SerialName("stopped") Stopped,
  }
}

@Serializable
data class Moment(val recording: String, val at: Instant, val category: String, val stage: Stage)

// ---- the floor from above ---------------------------------------------------------------

/** A floor that more cameras see, in metres from its top left. */
@Serializable
data class Floor(
  val kind: String,
  val picture: String,
  /** When it was drawn. */
  val drawn: Double,
  val width: Double,
  val height: Double,
  /** How large an individual is on it. */
  val size: Double,
  /** How far the middles of individuals are above it. */
  val level: Double,
  val cameras: Map<String, MapCamera>,
)

@Serializable
data class MapCamera(val view: CameraView, val exits: List<MapExit>)

/** How a camera hangs above the floor and looks at it, in metres and radians. */
@Serializable
data class CameraView(
  /** In halves of the picture's width. */
  val focal: Double,
  /** How much the lens bends lines. */
  val bend: Double,
  /** How far it looks down. */
  val tilt: Double,
  /** How far it hangs askew. */
  val roll: Double,
  val height: Double,
  val x: Double,
  val y: Double,
  /** Which way it looks, clockwise from the right. */
  val turn: Double,
)

@Serializable
data class MapExit(val name: String, val at: Point)
