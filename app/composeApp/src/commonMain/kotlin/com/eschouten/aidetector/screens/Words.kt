// What things are called on more than one page.
package com.eschouten.aidetector.screens

import androidx.compose.runtime.Composable
import com.eschouten.aidetector.api.Camera
import com.eschouten.aidetector.api.Detector
import com.eschouten.aidetector.api.Kind
import com.eschouten.aidetector.api.Recording
import com.eschouten.aidetector.api.Review
import com.eschouten.aidetector.api.Seen
import com.eschouten.aidetector.api.Snapshot
import com.eschouten.aidetector.api.Stage
import com.eschouten.aidetector.texts.capital
import com.eschouten.aidetector.texts.duration
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.Tone
import com.eschouten.aidetector.ui.loaded
import kotlin.time.Duration.Companion.seconds

/** Cow 412, or only the name where nobody says what it is. */
fun Kind?.called(name: String): String = capital(listOfNotNull(this?.one?.ifEmpty { null }, name).joinToString(" "))

/** A name that none of the others has: Barn 2 beside Barn. */
fun free(name: String, taken: Collection<String>): String =
  if (name !in taken) name else generateSequence(2) { it + 1 }.map { "$name $it" }.first { it !in taken }

val Kind.title: String get() = capital(many)

/** The kinds that are told apart. Only then the app speaks of who is who. */
val Snapshot.shownKinds: List<Kind> get() = kinds.filter { it.recognition != null }

/** What the part of the app with the cameras is called: the place where they are who are watched. */
val Snapshot.site: String get() = detectors.map { kind(it.kind)?.place }.distinct().singleOrNull() ?: t("Cameras")

fun Snapshot.called(kind: String?, seen: Seen): String? = seen.label?.let { kind(kind).called(it) }

/** The detectors of a camera that people chose; the one that follows who is who came with that. */
fun Snapshot.detectorsOf(camera: Camera): List<Detector> = camera.detectors.mapNotNull(::detector).filterNot { it.brought }

/** The kinds that are told apart on a camera. */
fun Snapshot.kindsOn(camera: Camera): List<Kind> = kinds.filter { camera.id in it.recognition?.cameras.orEmpty() }

/** What it is called to tell a kind apart, also as something that a camera is used for. */
fun Snapshot.recognising(kind: String?): String = t("Recognise {many}", "many" to kind(kind)?.many.orEmpty())

/** What a detector is called: by the person who chose it, or by the kind that it came for. */
fun Snapshot.called(detector: Detector): String = if (detector.brought) recognising(detector.kind) else detector.name

fun Snapshot.cameraName(id: String?): String? = id?.let { camera(it)?.name }

/** What recordings are called, by the folder they are in: as the detector that records there, or as
 *  the folder when that is not one. */
@Composable
fun categoryNames(): Map<String, String> {
  val session = LocalSession.current
  val categories = loaded("categories", session.revisions?.recordings) { session.api.categories() }.value.orEmpty()
  return categories.associate { category ->
    val names = category.detectors.mapNotNull(session.snapshot::detector).map { session.snapshot.called(it) }
    category.id to (names.distinct().singleOrNull() ?: capital(category.id))
  }
}

/** What a recording is called, by those [categories]; or by what is seen in it when that only hints
 *  at what its detector is about. */
fun Snapshot.called(recording: Recording, categories: Map<String, String>): String {
  val seen = detector(recording.detector)?.classes.orEmpty().filter { it.id in recording.confidences }
  return if (seen.isNotEmpty() && seen.all { it.hint }) seen.joinToString { it.name } else categories[recording.category] ?: capital(recording.category)
}

fun words(stage: Stage): String = when (stage) {
  Stage.Right -> t("Correct")
  Stage.Unchecked -> t("Not checked")
  Stage.Wrong -> t("False alarm")
}

/** Whether the detector was right, as far as anybody said so. */
val Stage.right: Boolean? get() = when (this) {
  Stage.Right -> true
  Stage.Unchecked -> null
  Stage.Wrong -> false
}

val Stage.tone: Tone get() = when (this) {
  Stage.Right -> Tone.Good
  Stage.Unchecked -> Tone.Quiet
  Stage.Wrong -> Tone.Bad
}

/** Who said whether the detector was right. */
fun judge(recording: Recording): String? {
  val review = recording.review
  return when {
    review?.source == Review.Reviewer.Telegram -> t("Checked in Telegram")
    review != null -> t("Checked by a user")
    recording.validationError != null -> t("The AI could not check it")
    recording.stage == Stage.Unchecked -> null
    recording.dino?.filtered == true -> t("Dismissed by the check on this computer")
    else -> t("Checked by the AI")
  }
}

/** How long a clip is, from which a fraction of a second is left out. */
fun length(recording: Recording): String = duration(maxOf(1, recording.duration.toInt()).seconds)
