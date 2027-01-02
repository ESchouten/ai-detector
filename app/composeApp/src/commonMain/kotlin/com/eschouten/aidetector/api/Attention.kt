// What asks for a person, and what people do about it.
package com.eschouten.aidetector.api

import kotlin.time.Instant
import kotlinx.datetime.LocalDateTime
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

@Serializable
data class Attention(
  /** What cannot wait comes first. */
  val now: List<Matter>,
  /** What was done or let go in the last days, the latest first. */
  val earlier: List<Matter>,
  /** What the connected system says is to come. */
  val coming: List<Coming>,
  /** How often the AI held back an alert in the last day. */
  @SerialName("held_back") val heldBack: Int,
)

/** Something that is to come, and for whom: the one that can wait least first, each with when. */
@Serializable
data class Coming(val called: String, val kind: String, val who: List<Who>)

/** Events that belong together, such as all the times in a day that one cow was mounted. */
@Serializable
data class Matter(
  /** What one is, in the words of its kind: in heat. */
  val called: String,
  val kind: String?,
  /** The one it is about, or while nobody can tell, those it can be about. */
  val who: List<Who>,
  val unnamed: List<Unnamed>,
  /** When nobody in it is known: those for whom the connected system says that this is to come. */
  @SerialName("can_be") val canBe: List<Who>,
  val state: State,
  /** It still is so, as far as anybody can tell, also after a person saw it. */
  @SerialName("goes_on") val goesOn: Boolean,
  /** Somebody has to go and look at once. */
  val go: Boolean,
  val best: Best?,
  /** By the clock of the computer that recorded it, as the times of a recording. */
  val since: LocalDateTime,
  val last: LocalDateTime,
  /** By their IDs, newest first. */
  val recordings: List<String>,
  val latest: Recording,
  /** Who last said something about it, and when. */
  val by: By?,
  val at: Instant?,
  val again: Instant?,
) {
  /** Those it can be: the first guess of each who has no name yet. */
  val guesses: List<String> get() = unnamed.mapNotNull { it.resembles.firstOrNull() }.distinct()

  /** It is about one of them, or somebody has to go there: it stands by itself. */
  val alone: Boolean get() = go || who.isNotEmpty()

  @Serializable
  enum class State {
    @SerialName("open") Open,
    @SerialName("later") Later,
    @SerialName("done") Done,
    @SerialName("wrong") Wrong,

    /** Nobody said anything about it in time. */
    @SerialName("past") Past,
  }
}

@Serializable
data class Who(
  val name: String,
  val facts: List<String>,
  /** Of somebody to look for: where it was seen last, if that was not long ago. */
  val last: Last? = null,
)

/** Somebody in it who has no name yet. */
@Serializable
data class Unnamed(val kind: String, val sighting: String, val resembles: List<String>)

@Serializable
data class By(val you: Boolean, val name: String?)

/** When it is best done, by a rule of thumb. */
@Serializable
data class Best(val since: LocalDateTime, val until: LocalDateTime)

/** What somebody does about a matter, or makes of it. */
@Serializable
data class Doing(
  val recordings: List<String>,
  /** Null takes back what was said. */
  val state: What?,
) {
  @Serializable
  enum class What {
    /** Not now: it rings again after a while. */
    @SerialName("later") Later,
    @SerialName("right") Right,
    @SerialName("wrong") Wrong,

    /** Without saying whether it is right. */
    @SerialName("seen") Seen,
  }
}
