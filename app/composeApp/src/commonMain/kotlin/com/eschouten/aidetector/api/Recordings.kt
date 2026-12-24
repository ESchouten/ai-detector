// What was recorded, who was seen, and the computer they are kept on.
package com.eschouten.aidetector.api

import kotlin.time.Instant
import kotlinx.datetime.LocalDate
import kotlinx.datetime.LocalDateTime
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.JsonPrimitive

/** What a person made of a recording, or else the AI that looked at it. */
@Serializable
enum class Stage {
  @SerialName("approved") Right,
  @SerialName("unvalidated") Unchecked,
  @SerialName("rejected") Wrong,
}

@Serializable
data class Recording(
  val id: String,
  val category: String,
  val stage: Stage,
  /** By the clock of the computer that recorded it. */
  val start: LocalDateTime,
  val duration: Double,
  val confidence: Double,
  val kind: String? = null,
  val detector: String? = null,
  val camera: String? = null,
  val review: Review? = null,
  /** Why the AI could not look at it. */
  @SerialName("validation_error") val validationError: String? = null,
  val individuals: List<Recorded>? = null,
  @SerialName("individuals_error") val individualsError: String? = null,
  val dino: DinoReview? = null,
  /** Its pictures and clips, by the names of their files. */
  val media: List<String>,
)

@Serializable
data class Review(val validated: Boolean, val source: Reviewer) {
  @Serializable
  enum class Reviewer { @SerialName("web") App, @SerialName("telegram") Telegram }
}

@Serializable
data class DinoReview(val decision: Decision, val filtered: Boolean = false) {
  @Serializable
  enum class Decision {
    @SerialName("likely_false") LikelyFalse,
    @SerialName("likely_real") LikelyReal,
    @SerialName("uncertain") Uncertain,
    @SerialName("learning") Learning,
    @SerialName("unavailable") Unavailable,
  }
}

/** Who is in a recording. */
@Serializable
data class Recorded(
  /** What the detector called it. */
  @SerialName("label") val category: String,
  override val sighting: String,
  override val name: String?,
  override val candidates: List<Candidate>,
) : Seen

@Serializable
data class Page(
  val items: List<Recording>,
  val total: Int,
  /** What to ask the next page with; none after the last. */
  val next: String?,
  /** How many are damaged. */
  val unreadable: Int,
)

/** Recordings that belong together, by the folder they are in. */
@Serializable
data class Category(
  val id: String,
  /** Those that record in it now. */
  val detectors: List<String>,
)

/** Which recordings to show; every one of them when nothing is chosen. */
@Serializable
data class Filter(
  val category: String? = null,
  val stage: Stage? = null,
  val camera: String? = null,
  val kind: String? = null,
  val individual: String? = null,
  val since: LocalDate? = null,
  val until: LocalDate? = null,
) {
  /** As the server is asked for them. */
  fun asked(): Map<String, String> = buildMap {
    category?.let { put("category", it) }
    stage?.let { put("stage", Stage.serializer().descriptor.getElementName(it.ordinal)) }
    camera?.let { put("camera", it) }
    kind?.let { put("kind", it) }
    individual?.let { put("individual", it) }
    since?.let { put("since", it.toString()) }
    until?.let { put("until", it.toString()) }
  }
}

// ---- individuals ------------------------------------------------------------------------

/** Everyone of a kind. */
@Serializable
data class Overview(
  val individuals: List<Individual>,
  /** Who is on each camera now. */
  val cameras: List<OnCamera>,
  /** Names from another system, given to who looks like someone else. */
  val doubts: List<Doubt>,
  /** When names are suggested and not given, for want of pictures. */
  @SerialName("only_suggested") val onlySuggested: When?,
) {
  @Serializable
  enum class When { @SerialName("always") Always, @SerialName("by_day") ByDay, @SerialName("at_night") AtNight }
}

@Serializable
data class Individual(
  val name: String,
  val sightings: List<String>,
  /** The latest of them, to show. */
  val shown: List<Sighting>,
  /** On how many days it was seen; from three on it is recognised well. */
  val days: Int,
  /** Another system or a reader gives this name, so changing it does not last. */
  val provided: Boolean,
  val last: Last?,
)

/** One time that someone was seen, with pictures `crop-1.jpg` and onwards. */
@Serializable
data class Sighting(val id: String, val seen: Instant, val pictures: Int)

@Serializable
data class Last(val camera: String, val at: Instant)

/** Someone with a name. */
@Serializable
data class Someone(val kind: String, val name: String, val last: Last?)

@Serializable
data class OnCamera(val camera: String, val names: List<String>, val unnamed: Int)

@Serializable
data class Doubt(val given: String, val suggested: String, val sighting: Sighting)

@Serializable
data class SightingDetail(
  val id: String,
  val seen: Instant,
  val pictures: Int,
  val name: String?,
  /** Around the individual in each picture, in its pixels. */
  val outlines: List<List<Point>>,
  val readings: List<Reading>,
)

/** A name that was read on the picture `read-<reader>-picture.jpg`, and where: left, top, right, bottom. */
@Serializable
data class Reading(val reader: String, val name: String, val box: List<Int>)

/** Something that another system knows of an individual. */
@Serializable
data class Fact(val name: String, val type: Type, val value: JsonPrimitive) {
  @Serializable
  enum class Type {
    @SerialName("text") Text,
    @SerialName("number") Number,
    @SerialName("days") Days,
    @SerialName("date") Date,
    /** One of a few English words, which the app translates. */
    @SerialName("word") Word,
  }
}

@Serializable
data class Naming(
  val sightings: List<String>,
  val name: String,
  /** A yes to the name that was suggested. */
  val confirmed: Boolean = false,
)

@Serializable
data class Named(val name: String)

@Serializable
data class Sightings(val sightings: List<String>)

@Serializable
data class Removal(val name: String?)

// ---- this computer and other devices ----------------------------------------------------

@Serializable
data class Access(val device: Device, val version: String, val preview: Boolean) {
  @Serializable
  enum class Device {
    /** The app runs on the computer of the server. */
    @SerialName("local") Local,
    @SerialName("paired") Paired,
    @SerialName("unpaired") Unpaired,
  }
}

@Serializable
data class PairingRequest(val code: String, val name: String)

@Serializable
data class Paired(val key: String)

@Serializable
data class PairedDevice(val id: String, val name: String, val paired: Double, val `this`: Boolean)

@Serializable
data class PairingCode(val code: String, val expires: Double, val addresses: List<String>)

@Serializable
data class Storage(val free: Long, val total: Long, val low: Boolean)

/** Bytes, and how many pictures of individuals there are. */
@Serializable
data class Used(val recordings: Long, val individuals: Long, val models: Long, val named: Int, val unnamed: Int)

/** The recordings from before a day, and a word for exactly these. */
@Serializable
data class Before(val count: Int, val agreed: String)

@Serializable
data class OldRemoval(val before: LocalDate, val agreed: String)

@Serializable
data class PictureCount(val pictures: Int)

@Serializable
data class Recovery(val possible: Boolean)
