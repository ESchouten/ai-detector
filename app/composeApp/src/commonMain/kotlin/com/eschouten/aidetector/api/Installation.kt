// What a person set, as the server gives it, and the changes the app asks for.
package com.eschouten.aidetector.api

import kotlin.time.Instant
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

/** All that a person set, in one piece, and what there is to choose from. */
@Serializable
data class Snapshot(
  val language: String,
  /** A person chose the language, or it came with the first camera. */
  val chosen: Boolean,
  val cameras: List<Camera>,
  val detectors: List<Detector>,
  /** The names of those that take alerts, in the app. */
  val phones: List<String>,
  val recipients: List<Recipient>,
  val alarm: Alarm?,
  val connections: List<Connection>,
  /** What a new connection to Google asks: the first, and the others when it does not answer, as each has a limit of its own. */
  @SerialName("google_models") val googleModels: List<String>,
  val kinds: List<Kind>,
  val agrigate: AgrigateAt?,
  val heartbeat: Heartbeat?,
  @SerialName("detector_presets") val detectorPresets: List<DetectorPreset>,
  @SerialName("identity_presets") val identityPresets: List<IdentityPreset>,
  val tasks: List<Task>,
  /** Preset files on this computer that could not be read. */
  val trouble: Trouble?,
) {
  fun camera(id: String?) = cameras.find { it.id == id }
  fun detector(id: String?) = detectors.find { it.id == id }
  fun kind(id: String?) = kinds.find { it.id == id }
  fun preset(id: String?) = detectorPresets.find { it.id == id }
}

/** The answer to every change. */
@Serializable
data class Changed(val id: String?, val snapshot: Snapshot)

// ---- cameras ----------------------------------------------------------------------------

@Serializable
data class Camera(
  val id: String,
  val name: String,
  val source: String,
  val onvif: Onvif?,
  /** The detectors that watch it. */
  val detectors: List<String>,
)

@Serializable
data class Onvif(val address: String, val profile: String? = null)

@Serializable
data class CameraChange(
  val name: String,
  val source: String,
  val onvif: Onvif? = null,
  /** The check in which this stream showed a picture. */
  val check: String? = null,
)

@Serializable
data class FoundCameras(val cameras: List<FoundCamera>, val complete: Boolean)

@Serializable
data class FoundCamera(val address: String, val name: String)

@Serializable
data class CameraLogin(val address: String, val username: String = "", val password: String = "", val channel: String? = null)

@Serializable
data class CameraStream(val source: String, val channels: List<Channel>, val onvif: Onvif?)

@Serializable
data class Channel(val id: String, val name: String)

@Serializable
data class CheckRequest(val source: String)

@Serializable
data class Check(val id: String)

// ---- detectors --------------------------------------------------------------------------

/** One of the things that the model of a detector knows, such as a raised tail. */
@Serializable
data class LookedFor(
  val id: String,
  val name: String,
  val on: Boolean,
  /** It only hints at what the detector is about, as a raised tail does at a calving. */
  val hint: Boolean,
)

@Serializable
data class Detector(
  val id: String,
  val name: String,
  val kind: String?,
  /** What it follows; none when a person wrote its settings. */
  val preset: PresetChoice?,
  /** It came with recognising a kind, and goes with it. */
  val brought: Boolean,
  val cameras: Map<String, Watched>,
  /** What there is to choose from; nothing when its settings do not say. */
  val classes: List<LookedFor>,
  val recipients: List<String>,
  val alarm: Boolean,
  /** It alerts the phones that take alerts. */
  val app: Boolean,
  val connection: String?,
  /** It has a question for an AI. */
  val asks: Boolean,
  /** The settings that a person changed of those that its preset gave, as the settings file calls them. */
  val changed: List<String> = emptyList(),
)

@Serializable
data class PresetChoice(
  val id: String,
  val mode: String? = null,
  @SerialName("auto_update") val autoUpdate: Boolean = true,
)

@Serializable
data class Watched(
  /** The part of the picture it looks at; all of it without one. */
  val area: List<Point>? = null,
)

@Serializable
data class DetectorChange(
  val name: String = "",
  val preset: PresetChoice? = null,
  val cameras: Map<String, Watched>,
  val recipients: List<String> = emptyList(),
  val alarm: Boolean = false,
  val app: Boolean = false,
  val connection: String? = null,
  /** What it does not look for, of the things that its model knows. */
  @SerialName("classes_off") val classesOff: Set<String>,
  /** What was changed of the settings that its preset gave goes back to those. */
  @SerialName("undo_changes") val undoChanges: Boolean = false,
)

/** Another way to do what a preset does. */
@Serializable
data class Mode(val id: String, val name: String, val about: String? = null)

@Serializable
data class DetectorPreset(
  val id: String,
  val name: String,
  val modes: List<Mode>,
  val kind: String?,
  /** What its model knows, as a new detector begins with it. */
  val classes: List<LookedFor>,
  /** It has a question for an AI. */
  val asks: Boolean,
)

/** Something that is offered for a camera, and the cameras that do it: what a [preset] detects, or
 *  without one to tell the individuals of a kind apart. */
@Serializable
data class Task(val kind: String?, val preset: String?, val cameras: List<String>)

// ---- who is told ------------------------------------------------------------------------

@Serializable
data class Recipient(val id: String, val name: String, val token: String, val chat: String, val quiet: QuietHours?)

@Serializable
data class QuietHours(val start: String, val end: String)

@Serializable
data class NewRecipient(val name: String, val token: String, val chat: String, val quiet: QuietHours? = null)

@Serializable
data class RecipientChange(
  val recipient: NewRecipient,
  /** The detectors that alert it; as they were without any. */
  val detectors: List<String>? = null,
  /** A person saw the test message arrive. */
  val received: Boolean = false,
)

@Serializable
enum class ChatKind { @SerialName("private") Private, @SerialName("group") Group, @SerialName("channel") Channel }

@Serializable
data class NewPairing(val token: String, val destination: ChatKind)

@Serializable
data class PairingLink(val id: String, val bot: String, val url: String, val expires: Double)

@Serializable
data class PairingState(val step: Step, val chat: PairedChat? = null) {
  @Serializable
  enum class Step {
    /** Nobody opened the link yet. */
    @SerialName("open") Open,
    /** Somebody did, and has to choose the group or channel. */
    @SerialName("choose") Choose,
    /** The chat was asked whether it is the right one. */
    @SerialName("confirm") Confirm,
    @SerialName("connected") Connected,
  }
}

@Serializable
data class PairedChat(val id: String, val name: String)

@Serializable
data class TestMessage(val token: String, val chat: String)

@Serializable
data class Alarm(val topic: String, val link: String, val outages: Boolean)

@Serializable
data class NewAlarm(val topic: String, val outages: Boolean = false)

@Serializable
data class AlarmChange(val alarm: NewAlarm, val detectors: List<String>)

@Serializable
data class Heartbeat(val url: String, val interval: Double)

// ---- an AI that looks again -------------------------------------------------------------

@Serializable
data class Connection(
  val id: String,
  val name: String? = null,
  /** The first is asked, the others when it does not answer. */
  val model: List<String>,
  val key: String? = null,
  val url: String? = null,
  val headers: Map<String, String> = emptyMap(),
)

@Serializable
data class NewConnection(
  val name: String,
  val model: List<String>,
  val key: String? = null,
  val url: String? = null,
  val headers: Map<String, String> = emptyMap(),
)

// ---- kinds and who is who ---------------------------------------------------------------

/** A kind of individual, with its words in the language of the installation. */
@Serializable
data class Kind(
  val id: String,
  val one: String,
  /** One of them in a sentence, as what is chosen or tapped: a cow. */
  val a: String,
  val many: String,
  /** Where they are, as a title: the barn. */
  val place: String?,
  /** The shape of what they wear with their name on it, as the path of an SVG. */
  val tag: String?,
  /** How they are told apart; not at all without it. */
  val recognition: Recognition?,
  /** There are pictures or names of them. */
  val kept: Boolean,
  /** Agrigate can say who they are. */
  val agrigate: Boolean,
)

@Serializable
data class Recognition(
  val preset: PresetChoice?,
  /** By their looks, and not only by what is read or told. */
  val recognises: Boolean,
  val cameras: List<String>,
  /** The cameras where a number they wear is read; none when nothing can read it. */
  val reading: List<String>?,
)

@Serializable
data class IdentityPreset(
  val id: String,
  val kind: String,
  val modes: List<Mode>,
  /** It brings a detector, so it is offered for a kind that nothing watches yet. */
  val watches: Boolean,
)

@Serializable
data class RecognitionChange(val preset: PresetChoice, val cameras: Map<String, Watched>? = null)

@Serializable
data class ReadingChange(val cameras: List<String>)

@Serializable
data class AgrigateAt(val url: String, val token: String? = null)

@Serializable
data class AgrigateState(val trouble: AgrigateTrouble?, val upstreams: List<Upstream>, val places: List<Place>)

@Serializable
enum class AgrigateTrouble { @SerialName("unreachable") Unreachable, @SerialName("token") Token }

/** What Agrigate has it from itself, such as the program that manages the herd. */
@Serializable
data class Upstream(
  val name: String,
  val connected: Boolean,
  /** Null while it is not connected either: it is still connecting. */
  val fault: Fault?,
  /** What Agrigate says of it, in its own words. */
  val said: String?,
) {
  @Serializable
  enum class Fault { @SerialName("unreachable") Unreachable, @SerialName("refused") Refused, @SerialName("unexpected") Unexpected }
}

/** Where Agrigate knows who is there, such as a milking robot. */
@Serializable
data class Place(
  val name: String,
  /** What such a place is called: a milking robot. */
  val kind: String?,
  /** The program that Agrigate asks, when it does not ask the place itself. */
  val through: String?,
  /** Null when Agrigate tells of no such place, though a camera is marked for it. */
  val connected: Boolean?,
  val last: Visitor?,
  val cameras: Map<String, Exit>,
)

@Serializable
data class Visitor(val name: String, val at: Instant)

/** Where the individuals of a place come out in a camera's picture. */
@Serializable
data class Exit(
  val at: Point?,
  /** A person marked it; otherwise it is learned from what is seen. */
  val marked: Boolean,
  @SerialName("let_out") val letOut: Int,
  val named: Tally?,
)

@Serializable
data class Tally(val left: Int, val named: Int)

@Serializable
data class FoundAgrigate(val url: String, val token: Boolean)
