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

val Kind.title: String get() = capital(many)

/** The kinds that are told apart, or of which there still are names. */
val Snapshot.shownKinds: List<Kind> get() = kinds.filter { it.recognition != null || it.kept }

fun Snapshot.called(kind: String?, seen: Seen): String? = seen.label?.let { kind(kind).called(it) }

/** The detectors of a camera that people chose; the one that follows who is who came with that. */
fun Snapshot.detectorsOf(camera: Camera): List<Detector> = camera.detectors.mapNotNull(::detector).filterNot { it.brought }

/** The kinds that are told apart on a camera. */
fun Snapshot.kindsOn(camera: Camera): List<Kind> = kinds.filter { camera.id in it.recognition?.cameras.orEmpty() }

fun Snapshot.cameraName(id: String?): String? = id?.let { camera(it)?.name }

/** What recordings are called, by the folder they are in. */
@Composable
fun categoryNames(): Map<String, String> {
  val session = LocalSession.current
  val categories = loaded("categories", session.revisions?.recordings) { session.api.categories() }.value.orEmpty()
  return categories.associate { it.id to (session.snapshot.preset(it.preset)?.name ?: capital(it.id)) }
}

fun Map<String, String>.of(recording: Recording): String = this[recording.category] ?: capital(recording.category)

fun words(stage: Stage): String = when (stage) {
  Stage.Right -> t("Correct")
  Stage.Unchecked -> t("Not checked")
  Stage.Wrong -> t("False alarm")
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
