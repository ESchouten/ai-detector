package com.eschouten.aidetector.api

import io.ktor.http.encodeURLParameter
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive

// Every call of the API, typed: one function per endpoint, grouped as the server's modules are.

// ---- access -------------------------------------------------------------------------------

suspend fun Api.pair(code: String, name: String): Paired = post("/pair", PairRequest(code, name))
suspend fun Api.devices(): List<Device> = get("/devices")
suspend fun Api.forgetDevice(id: String) = delete("/devices/${part(id)}")
suspend fun Api.newPairingCode(): PairingCode = send(io.ktor.http.HttpMethod.Post, "/devices/pairing").let { read(it) }

// ---- monitoring ---------------------------------------------------------------------------

suspend fun Api.runtime(): RuntimeStatus = get("/runtime")
suspend fun Api.startMonitoring(): RuntimeStatus = read(send(io.ktor.http.HttpMethod.Post, "/runtime/start"))
suspend fun Api.stopMonitoring(): RuntimeStatus = read(send(io.ktor.http.HttpMethod.Post, "/runtime/stop"))
suspend fun Api.detectorLog(): String = read(send(io.ktor.http.HttpMethod.Get, "/logs/detector"))

// ---- settings -----------------------------------------------------------------------------

suspend fun Api.settings(): JsonObject = get("/settings")
suspend fun Api.replaceSettings(settings: JsonObject, opened: JsonObject) = putOnly("/settings", Replacement(settings, opened))
suspend fun Api.recovery(): Recovery = get("/settings/recovery")
suspend fun Api.recover() = post("/settings/recover")
suspend fun Api.restore(name: String, backup: ByteArray) = upload("/settings/restore", name, backup)
suspend fun Api.setLanguage(language: String) = putOnly("/settings/language", LanguageChange(language))
suspend fun Api.heartbeat(): Heartbeat? = get<Heartbeat?>("/settings/heartbeat")
suspend fun Api.setHeartbeat(heartbeat: Heartbeat?) =
  if (heartbeat == null) putOnly<JsonElement>("/settings/heartbeat", JsonNull) else putOnly("/settings/heartbeat", heartbeat)

// ---- cameras ------------------------------------------------------------------------------

suspend fun Api.cameras(): List<Camera> = get("/cameras")
suspend fun Api.searchCameras(): CameraSearch = read(send(io.ktor.http.HttpMethod.Post, "/cameras/search"))
suspend fun Api.connectCamera(connection: Connection): Stream = post("/cameras/connect", connection)
suspend fun Api.checkCamera(source: String): Check = post("/cameras/checks", CheckRequest(source))
fun Api.checkPicture(check: String): String = url("/cameras/checks/${part(check)}/picture.jpg")
suspend fun Api.addCamera(camera: CameraChange): Saved = post("/cameras", camera)
suspend fun Api.changeCamera(id: String, camera: CameraChange): Saved = put("/cameras/${part(id)}", camera)
suspend fun Api.removeCamera(id: String) = delete("/cameras/${part(id)}")
suspend fun Api.history(hours: Int): History = get("/cameras/history", mapOf("hours" to hours))

// ---- detectors and setup ------------------------------------------------------------------

suspend fun Api.detectorPresets(): List<Choice> = get("/presets/detectors")
suspend fun Api.detectorPreset(id: String, mode: String?): JsonObject = get("/presets/detectors/${part(id)}", mapOf("mode" to mode))
/** Each saved detector as the settings have it, with its `id`, and `identity` when an identity preset brought it. */
suspend fun Api.detectors(): List<JsonObject> = get("/detectors")
suspend fun Api.addDetector(detector: JsonObject): Saved = post("/detectors", detector)
suspend fun Api.changeDetector(id: String, detector: JsonObject): Saved = put("/detectors/${part(id)}", detector)
suspend fun Api.removeDetector(id: String) = delete("/detectors/${part(id)}")
suspend fun Api.tasks(): List<Task> = get("/setup/tasks")
suspend fun Api.chooseTasks(chosen: List<TaskChoice>) = putOnly("/setup/tasks", chosen)

// ---- alerts -------------------------------------------------------------------------------

suspend fun Api.beginTelegram(token: String, destination: Destination): Pairing = post("/telegram/pairings", PairingRequest(token, destination))
suspend fun Api.pollTelegram(id: String): PairingState = read(send(io.ktor.http.HttpMethod.Post, "/telegram/pairings/${part(id)}/poll"))
suspend fun Api.cancelTelegram(id: String) = delete("/telegram/pairings/${part(id)}")
suspend fun Api.testTelegram(token: String, chat: String) = postOnly("/telegram/test", TestMessage(token, chat))
suspend fun Api.recipients(): List<Recipient> = get("/recipients")
suspend fun Api.addRecipient(change: RecipientChange): Saved = post("/recipients", change)
suspend fun Api.changeRecipient(id: String, change: RecipientChange): Saved = put("/recipients/${part(id)}", change)
suspend fun Api.removeRecipient(id: String) = delete("/recipients/${part(id)}")
suspend fun Api.alarm(): Alarm = get("/alarm")
suspend fun Api.saveAlarm(change: AlarmChange) = putOnly("/alarm", change)
suspend fun Api.removeAlarm() = delete("/alarm")
suspend fun Api.alarmOutages(enabled: Boolean) = putOnly("/alarm/outages", Outages(enabled))
suspend fun Api.testAlarm(topic: String) = postOnly("/alarm/test", AlarmTest(topic))

// ---- AI connections -----------------------------------------------------------------------

suspend fun Api.connections(): List<JsonObject> = get("/connections")
suspend fun Api.addConnection(connection: JsonObject): Saved = post("/connections", connection)
suspend fun Api.changeConnection(id: String, connection: JsonObject): Saved = put("/connections/${part(id)}", connection)
suspend fun Api.removeConnection(id: String) = delete("/connections/${part(id)}")
suspend fun Api.testConnection(connection: JsonObject) = postOnly("/connections/test", connection)

// ---- recordings ---------------------------------------------------------------------------

/** Which recordings are shown; days as yyyy-mm-dd, both included. */
data class RecordingFilter(
  val category: String? = null,
  val stage: Stage? = null,
  val individual: String? = null,
  val kind: String? = null,
  val since: String? = null,
  val until: String? = null,
) {
  fun query(): Map<String, Any?> = mapOf(
    "category" to category,
    "stage" to stage?.let { ApiJson.encodeToJsonElement(Stage.serializer(), it).let { s -> (s as JsonPrimitive).content } },
    "individual" to individual, "kind" to kind, "since" to since, "until" to until,
  )
}

suspend fun Api.recordingCategories(): Categories = get("/recordings/categories")
suspend fun Api.recordings(filter: RecordingFilter, offset: Int, limit: Int): RecordingPage =
  get("/recordings", filter.query() + mapOf("offset" to offset, "limit" to limit))
suspend fun Api.recordingCount(filter: RecordingFilter): Int = get("/recordings/count", filter.query())
fun Recording.path(api: Api) = "/recordings/${api.part(category)}/${api.part(folder.wire)}/${api.part(timestamp)}"
suspend fun Api.review(recording: Recording, validated: Boolean?): Recording = put("${recording.path(this)}/review", Review(validated))
/** The stage each recording has now, as reviews elsewhere may have changed it (at most 100). */
suspend fun Api.stages(addresses: List<Address>): List<Reviewed> = post("/recordings/reviews", addresses)
suspend fun Api.removeRecording(recording: Recording) = delete(recording.path(this))
fun Api.recordingFile(recording: Recording, file: String) = url("${recording.path(this)}/${part(file)}")
fun Api.export(filter: RecordingFilter, photosOnly: Boolean): String =
  url("/recordings/export") + query(filter.query() + mapOf("content" to if (photosOnly) "photos" else null))

val Stage.wire: String get() = (ApiJson.encodeToJsonElement(Stage.serializer(), this) as JsonPrimitive).content

// ---- identities ---------------------------------------------------------------------------

suspend fun Api.kinds(): List<Kind> = get("/identities/kinds")
suspend fun Api.identityPresets(): List<IdentityChoice> = get("/presets/identities")
suspend fun Api.followIdentity(change: IdentityChange) = putOnly("/identities", change)
suspend fun Api.stopIdentity(kind: String) = delete("/identities/${part(kind)}")
suspend fun Api.overview(kind: String): Overview = get("/identities/${part(kind)}/overview")
suspend fun Api.names(kind: String): List<String> = get("/identities/${part(kind)}/names")
suspend fun Api.seen(kind: String): Seen = get("/identities/${part(kind)}/seen")
suspend fun Api.name(kind: String, naming: Naming): GivenName = post("/identities/${part(kind)}/name", naming)
suspend fun Api.unname(kind: String, sightings: List<String>) = postOnly("/identities/${part(kind)}/unname", ChosenSightings(sightings))
suspend fun Api.discard(kind: String, sightings: List<String>) = postOnly("/identities/${part(kind)}/discard", ChosenSightings(sightings))
suspend fun Api.removeName(kind: String, name: String?) = postOnly("/identities/${part(kind)}/remove", NameRemoval(name))
suspend fun Api.sighting(kind: String, id: String): SightingDetail = get("/identities/${part(kind)}/sightings/${part(id)}")
fun Api.sightingPicture(kind: String, id: String, picture: String) = url("/identities/${part(kind)}/sightings/${part(id)}/${part(picture)}")
suspend fun Api.facts(kind: String, name: String): Map<String, JsonPrimitive> = get("/identities/${part(kind)}/facts/${part(name)}")
suspend fun Api.factList(kind: String): List<FactKind> = get("/kinds/${part(kind)}/facts")
suspend fun Api.maps(): List<FloorMap> = get("/identities/maps")
fun Api.mapPicture(kind: String, picture: String) = url("/identities/${part(kind)}/maps/${part(picture)}")
suspend fun Api.identityStorage(): IdentityStorage? = get<IdentityStorage?>("/identities/storage")
suspend fun Api.identityExportCount(): Int = get("/identities/export/count")
fun Api.identityExport() = url("/identities/export")
suspend fun Api.agrigate(): ProviderState? = get<ProviderState?>("/providers/agrigate")
suspend fun Api.connectAgrigate(change: ProviderChange?) =
  if (change == null) putOnly<JsonElement>("/providers/agrigate", JsonNull) else putOnly("/providers/agrigate", change)
suspend fun Api.findAgrigate(): List<FoundSystem> = read(send(io.ktor.http.HttpMethod.Post, "/providers/agrigate/search"))
suspend fun Api.markPlace(change: PlaceChange) = putOnly("/providers/agrigate/places", change)
/** The followed cameras every reader of the kind reads, or null without a reader. */
suspend fun Api.readerCameras(kind: String): List<String>? = get<List<String>?>("/identities/${part(kind)}/readers")
suspend fun Api.chooseReaderCameras(kind: String, cameras: List<String>) = putOnly("/identities/${part(kind)}/readers", ReaderCameras(cameras))

@kotlinx.serialization.Serializable
data class FactKind(val id: String, val type: String, val unit: String? = null, val choices: List<String> = emptyList())

// ---- storage ------------------------------------------------------------------------------

suspend fun Api.space(): Space = get("/storage")
suspend fun Api.recordingsBefore(day: String): Before = get("/storage/recordings", mapOf("before" to day))
suspend fun Api.removeRecordingsBefore(day: String, revision: String): Int = post("/storage/recordings/remove", RecordingRemoval(day, revision))
suspend fun Api.clearModels() = post("/storage/models/clear")
fun Api.diagnostics() = url("/logs/diagnostics")
fun Api.backup() = url("/settings/backup")

private fun query(values: Map<String, Any?>): String =
  values.filterValues { it != null }.entries.joinToString("&", prefix = "?") { (key, value) ->
    "$key=${value.toString().encodeURLParameter()}"
  }.let { if (it == "?") "" else it }
