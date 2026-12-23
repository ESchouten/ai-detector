package com.eschouten.aidetector.api

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject

// The API's words, as config/api.schema.json describes them (ApiSchemaTest checks that they agree).
// Names are as there, in camelCase: the client's JSON writes them in snake_case. What the server
// says as a code (a problem, a reason, a state) stays a code here: the words are the app's.

// ---- access -------------------------------------------------------------------------------

@Serializable
enum class DeviceAccess { @SerialName("local") Local, @SerialName("paired") Paired, @SerialName("unpaired") Unpaired }

@Serializable
data class AccessState(val device: DeviceAccess, val version: String, val preview: Boolean)

@Serializable
data class PairRequest(val code: String, val name: String = "")

@Serializable
data class Paired(val key: String, val id: String)

@Serializable
data class Device(
  val id: String,
  val name: String,
  val created: Double,
  val expires: Double,
  @SerialName("this") val current: Boolean,
)

@Serializable
data class PairingCode(
  val code: String,
  val expires: Double,
  /** Where the device to pair finds this server: by name, then by each address. */
  val addresses: List<String>,
)

@Serializable
data class Saved(val id: String)

// ---- monitoring ---------------------------------------------------------------------------

@Serializable
enum class Phase {
  @SerialName("stopped") Stopped, @SerialName("checking") Checking, @SerialName("starting") Starting,
  @SerialName("running") Running, @SerialName("stopping") Stopping, @SerialName("failed") Failed,
}

@Serializable
enum class Readiness {
  @SerialName("idle") Idle, @SerialName("preparing") Preparing, @SerialName("connecting") Connecting,
  @SerialName("monitoring") Monitoring, @SerialName("degraded") Degraded, @SerialName("failed") Failed,
}

@Serializable
enum class CameraState {
  @SerialName("connecting") Connecting, @SerialName("receiving") Receiving, @SerialName("monitoring") Monitoring,
  @SerialName("offline") Offline, @SerialName("failed") Failed, @SerialName("paused") Paused,
}

/** What went wrong, as a code the app words, with what the words need. */
@Serializable
data class Trouble(val code: String, val params: Map<String, JsonElement> = emptyMap())

@Serializable
data class Behind(val detector: String, val waitingDelivery: Boolean)

@Serializable
data class CameraStatus(
  val id: String,
  val state: CameraState,
  val lastFrameAt: String? = null,
  /** Why it is offline: a reason of the detector's, or `no_frames`. */
  val offline: String? = null,
  val behind: Behind? = null,
  val recordingFailed: List<String> = emptyList(),
)

@Serializable
data class Preparation(val reason: String?, val detector: String? = null)

@Serializable
data class Issue(val detector: String, val destination: String)

@Serializable
data class Engine(val detector: String, val engine: String)

@Serializable
data class RuntimeStatus(
  val phase: Phase,
  val readiness: Readiness,
  val monitoring: Boolean,
  val trouble: Trouble? = null,
  val failing: Boolean = false,
  val restartAt: String? = null,
  val cameras: List<CameraStatus> = emptyList(),
  val preparation: Preparation? = null,
  val gettingReady: String? = null,
  val notice: String? = null,
  val issues: List<Issue> = emptyList(),
  val engines: List<Engine> = emptyList(),
  val storageLow: Long? = null,
)

// ---- settings -----------------------------------------------------------------------------

@Serializable
data class Replacement(val settings: JsonObject, val opened: JsonObject)

@Serializable
data class Recovery(val available: Boolean)

@Serializable
@SerialName("Language")
data class LanguageChange(val language: String)

@Serializable
data class Heartbeat(val url: String, val interval: Double = 60.0)

// ---- cameras ------------------------------------------------------------------------------

@Serializable
data class Onvif(val address: String, val profile: String? = null)

@Serializable
data class Camera(
  val id: String,
  val name: String,
  val source: String,
  val onvif: Onvif? = null,
  val detectors: List<String>,
)

@Serializable
data class CameraChange(val name: String, val source: String, val check: String? = null, val onvif: Onvif? = null)

@Serializable
data class Found(val address: String, val name: String)

@Serializable
@SerialName("Search")
data class CameraSearch(val cameras: List<Found>, val complete: Boolean)

@Serializable
data class Connection(
  val address: String = "",
  val username: String = "",
  val password: String = "",
  val stream: String = "",
  val profile: String? = null,
)

@Serializable
data class Profile(val token: String, val name: String)

@Serializable
data class Stream(val source: String, val profiles: List<Profile>, val onvif: Onvif?)

@Serializable
data class CheckRequest(val source: String)

@Serializable
data class Check(val id: String)

@Serializable
enum class WatchState {
  @SerialName("watched") Watched, @SerialName("connecting") Connecting, @SerialName("offline") Offline,
  @SerialName("paused") Paused, @SerialName("stopped") Stopped,
}

@Serializable
data class Stretch(val since: String, val until: String, val state: WatchState)

@Serializable
data class CameraHistory(val id: String, val name: String, val stretches: List<Stretch>, val recordings: List<Recording>)

@Serializable
data class History(val since: String, val until: String, val cameras: List<CameraHistory>, val others: List<Recording>)

// ---- detectors and setup ------------------------------------------------------------------

/** A preset to choose, with its modes, about one kind of individual or none. */
@Serializable
data class Choice(val id: String, val modes: List<String>, val kind: String?)

/** Something setup offers to do on cameras, as a preset does it. */
@Serializable
data class Task(val id: String, val kind: String, val preset: String, val identity: Boolean, val cameras: List<String>)

@Serializable
data class TaskChoice(val preset: String, val identity: Boolean = false, val cameras: List<String>)

// ---- alerts -------------------------------------------------------------------------------

@Serializable
enum class Destination { @SerialName("private") Private, @SerialName("group") Group, @SerialName("channel") Channel }

@Serializable
data class PairingRequest(val token: String, val destination: Destination = Destination.Private)

@Serializable
data class Bot(val name: String, val username: String)

@Serializable
data class Pairing(val id: String, val bot: Bot, val url: String, val expires: Double)

@Serializable
enum class PairingProgress {
  @SerialName("waiting") Waiting, @SerialName("choosing") Choosing,
  @SerialName("confirming") Confirming, @SerialName("matched") Matched,
}

@Serializable
data class Chat(val id: String, val name: String)

@Serializable
data class PairingState(val state: PairingProgress, val chat: Chat? = null)

@Serializable
data class TestMessage(val token: String, val chat: String)

@Serializable
data class Recipient(
  val id: String,
  val name: String,
  val token: String,
  val chat: String,
  val quiet: Map<String, String>? = null,
  val detectors: List<String>,
)

@Serializable
data class RecipientChange(val recipient: JsonObject, val detectors: List<String>? = null, val received: Boolean)

@Serializable
data class Alarm(val topic: String, val saved: Boolean, val outages: Boolean, val link: String, val detectors: List<String>)

@Serializable
data class AlarmChange(val topic: String, val detectors: List<String>)

@Serializable
data class AlarmTest(val topic: String)

@Serializable
data class Outages(val enabled: Boolean)

// ---- recordings ---------------------------------------------------------------------------

@Serializable
enum class Stage { @SerialName("approved") Approved, @SerialName("unvalidated") Unvalidated, @SerialName("rejected") Rejected }

@Serializable
data class Categories(val categories: List<String>, val presets: Map<String, String>)

@Serializable
data class CropMetadata(val x1: Int, val y1: Int, val x2: Int, val y2: Int)

@Serializable
data class CandidateMetadata(val name: String, val score: Double)

@Serializable
data class IndividualMetadata(
  val track: Int,
  val kind: String = "",
  val label: String,
  val sighting: String,
  val name: String?,
  val candidates: List<CandidateMetadata>,
)

@Serializable
enum class ReviewSource { @SerialName("web") Web, @SerialName("telegram") Telegram }

@Serializable
data class ManualReview(val validated: Boolean, val source: ReviewSource, val reviewedAt: String)

@Serializable
data class DinoReview(val decision: String, val filtered: Boolean = false)

@Serializable
data class Recording(
  val timestamp: String,
  val eventId: String? = null,
  val detector: String? = null,
  val kind: String? = null,
  val camera: String? = null,
  val validated: Boolean?,
  val confidence: Double,
  val confidences: Map<String, Double>,
  val detections: Int,
  val start: String,
  val end: String,
  val duration: Double,
  val crop: CropMetadata? = null,
  val validationError: String? = null,
  val dino: DinoReview? = null,
  val individuals: List<IndividualMetadata>? = null,
  val individualsError: String? = null,
  val review: ManualReview? = null,
  val category: String,
  val folder: Stage,
  val stage: Stage,
)

@Serializable
@SerialName("Page")
data class RecordingPage(val items: List<Recording>, val next: Int, val more: Boolean, val unreadable: Int)

@Serializable
data class Review(val validated: Boolean?)

@Serializable
data class Address(val category: String, val folder: Stage, val timestamp: String)

@Serializable
data class Reviewed(val address: Address, val stage: Stage)

// ---- identities ---------------------------------------------------------------------------

@Serializable
data class Kind(val id: String, val followed: Boolean, val recognised: Boolean, val places: Boolean)

@Serializable
data class Following(val mode: String?, val autoUpdate: Boolean, val watched: JsonObject)

@Serializable
data class IdentityChoice(val id: String, val modes: List<String>, val kind: String, val cameras: Boolean, val followed: Following?)

@Serializable
data class Watched(val area: List<List<Double>>? = null)

@Serializable
data class IdentityChange(
  val id: String,
  val mode: String? = null,
  val autoUpdate: Boolean = true,
  val watched: Map<String, Watched>? = null,
)

@Serializable
data class Sighting(val kind: String, val id: String, val seen: String, val crops: Int, val outlines: List<List<List<Int>>>)

@Serializable
data class NamedIndividual(val name: String, val ids: List<String>, val shown: List<Sighting>, val days: Int, val provided: Boolean)

@Serializable
data class Overview(val named: List<NamedIndividual>, val colour: Boolean)

@Serializable
data class OnCamera(val id: String, val name: String, val names: List<String>, val unnamed: Int)

@Serializable
data class Last(val camera: String, val seen: String)

@Serializable
data class Suspect(val given: String, val suggested: String, val sighting: Sighting)

@Serializable
data class GraySeen(val threshold: Double? = null)

@Serializable
data class Seen(
  val threshold: Double?,
  val gray: GraySeen?,
  val cameras: List<OnCamera>,
  val last: Map<String, Last>,
  val suspects: List<Suspect>,
)

@Serializable
data class Naming(val sightings: List<String>, val name: String, val confirmed: Boolean = false)

@Serializable
data class GivenName(val name: String)

@Serializable
data class ChosenSightings(val sightings: List<String>)

@Serializable
data class NameRemoval(val name: String?)

@Serializable
data class Read(val reader: String, val name: String, val box: List<Int>)

@Serializable
data class SightingDetail(
  val kind: String,
  val id: String,
  val seen: String,
  val crops: Int,
  val outlines: List<List<List<Int>>>,
  val name: String?,
  val reads: List<Read>,
)

@Serializable
data class CameraView(
  val focal: Double, val bend: Double, val tilt: Double, val roll: Double,
  val height: Double, val x: Double, val y: Double, val turn: Double,
)

@Serializable
data class MapExit(val name: String, val at: List<Double>)

@Serializable
data class MapCamera(val id: String, val name: String, val view: CameraView, val exits: List<MapExit>)

@Serializable
data class FloorMap(
  val kind: String,
  val picture: String,
  val drawn: Double,
  val width: Double,
  val height: Double,
  val size: Double,
  val level: Double,
  val places: Int,
  val cameras: List<MapCamera>,
)

@Serializable
data class Tally(val left: Int, val named: Int)

@Serializable
data class PlaceOnCamera(val exit: List<Double>?, val marked: Boolean, val counted: Int, val tally: Tally?)

@Serializable
data class ProviderPlace(
  val name: String,
  val kind: String?,
  val program: String?,
  val connected: Boolean,
  val last: JsonObject?,
  val cameras: Map<String, PlaceOnCamera>,
)

@Serializable
enum class ProviderProblem { @SerialName("unreachable") Unreachable, @SerialName("token") Token }

@Serializable
data class ProviderState(val url: String, val token: String, val problem: ProviderProblem?, val places: List<ProviderPlace>)

@Serializable
data class ProviderChange(val url: String, val token: String = "")

@Serializable
data class FoundSystem(val url: String, val token: Boolean)

@Serializable
data class PlaceChange(val camera: String, val place: String, val exit: JsonElement?)

@Serializable
data class ReaderCameras(val cameras: List<String>)

@Serializable
@SerialName("Storage")
data class IdentityStorage(val bytes: Long, val named: Int, val other: Int)

// ---- storage ------------------------------------------------------------------------------

@Serializable
data class Space(val available: Long, val total: Long, val low: Boolean)

@Serializable
data class Before(val count: Int, val revision: String)

@Serializable
data class RecordingRemoval(val before: String, val revision: String)

// ---- live ---------------------------------------------------------------------------------

/** What the app looks at, sent on the live socket whenever it changes. */
@Serializable
data class Looking(val pictures: List<String>, val frames: List<String>)

/** Who a tracked box is, once its pictures were saved as a sighting. */
@Serializable
data class LiveIdentity(val kind: String, val sighting: String, val name: String?, val candidates: List<CandidateMetadata>)

/** Something the detector found, in pixels of the picture. */
@Serializable
data class LiveBox(
  val x1: Int,
  val y1: Int,
  val x2: Int,
  val y2: Int,
  val label: String?,
  val confidence: Double?,
  val trackId: Int?,
  val outline: List<List<Int>>,
  val identity: LiveIdentity?,
)

@Serializable
data class LiveImage(val width: Int, val height: Int)

/** What one detector found in the newest picture of a camera. */
@Serializable
data class LiveFrame(
  val camera: String,
  val detector: String,
  val validFor: Double,
  val image: LiveImage,
  val boxes: List<LiveBox>,
)
