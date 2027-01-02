package com.eschouten.aidetector.api

import io.ktor.client.HttpClient
import io.ktor.client.plugins.HttpTimeout
import io.ktor.client.plugins.HttpTimeoutConfig
import io.ktor.client.plugins.defaultRequest
import io.ktor.client.plugins.timeout
import io.ktor.client.plugins.websocket.WebSockets
import io.ktor.client.plugins.websocket.webSocketSession
import io.ktor.client.request.HttpRequestBuilder
import io.ktor.client.request.bearerAuth
import io.ktor.client.request.forms.formData
import io.ktor.client.request.forms.submitFormWithBinaryData
import io.ktor.client.request.header
import io.ktor.client.request.parameter
import io.ktor.client.request.prepareGet
import io.ktor.client.request.request
import io.ktor.client.request.setBody
import io.ktor.client.statement.HttpResponse
import io.ktor.client.statement.bodyAsChannel
import io.ktor.client.statement.bodyAsText
import io.ktor.http.ContentType
import io.ktor.http.Headers
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpMethod
import io.ktor.http.HttpMethod.Companion.Delete
import io.ktor.http.HttpMethod.Companion.Get
import io.ktor.http.HttpMethod.Companion.Post
import io.ktor.http.HttpMethod.Companion.Put
import io.ktor.http.URLBuilder
import io.ktor.http.appendPathSegments
import io.ktor.http.contentType
import io.ktor.http.isSuccess
import io.ktor.http.takeFrom
import io.ktor.utils.io.ByteReadChannel
import io.ktor.websocket.WebSocketSession
import kotlinx.coroutines.CancellationException
import kotlinx.datetime.LocalDate
import kotlinx.serialization.SerializationException
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.encodeToJsonElement
import kotlinx.serialization.json.put
import kotlinx.serialization.serializer

/** Anything the server says that this version does not know is left out, so that a phone's app
 *  goes on with a server that is newer. */
val json = Json {
  ignoreUnknownKeys = true
  coerceInputValues = true
}

/** Where an installation answers, and the key that lets this device in; a browser has a cookie. */
data class Server(val address: String, val key: String? = null)

/** The server of an installation: every call answers, or throws a [Problem]. The [language] is
 *  what it speaks as long as nobody chose another. */
class Api(private val server: Server, private val language: String? = null) : AutoCloseable {
  val http = HttpClient {
    install(WebSockets) { pingIntervalMillis = 20_000 }
    install(HttpTimeout) {
      connectTimeoutMillis = 10_000
      requestTimeoutMillis = 60_000
    }
    defaultRequest {
      server.key?.let { bearerAuth(it) }
      language?.let { header(HttpHeaders.AcceptLanguage, it) }
    }
  }

  override fun close() = http.close()

  private fun url(vararg path: String, query: Map<String, String> = emptyMap()): String =
    URLBuilder(server.address).apply {
      appendPathSegments("api", "v1", *path)
      query.forEach { (name, value) -> parameters.append(name, value) }
    }.buildString()

  private suspend inline fun <reified T> ask(
    method: HttpMethod,
    vararg path: String,
    body: JsonElement? = null,
    noinline more: HttpRequestBuilder.() -> Unit = {},
  ): T {
    val response = reach {
      http.request(url(*path)) {
        this.method = method
        if (body != null) {
          contentType(ContentType.Application.Json)
          setBody(body.toString())
        }
        more()
      }
    }
    return read(response)
  }

  private suspend inline fun <reified T> read(response: HttpResponse): T {
    val text = reach { response.bodyAsText() }
    if (!response.status.isSuccess()) throw problem(text, response.status.value)
    return when (T::class) {
      Unit::class -> Unit as T
      String::class -> text as T
      else -> json.decodeFromString(serializer<T>(), text)
    }
  }

  private fun problem(text: String, status: Int): Problem = try {
    Problem(json.decodeFromString<Trouble>(text))
  } catch (_: SerializationException) {
    Problem(Problem.FAULT, mapOf("detail" to JsonPrimitive(status)))
  }

  private suspend inline fun <T> reach(call: () -> T): T = try {
    call()
  } catch (stopped: CancellationException) {
    throw stopped
  } catch (known: Problem) {
    throw known
  } catch (failed: Exception) {
    throw Problem(Problem.NO_CONNECTION, cause = failed)
  }

  /** A file of the server, which [take] gets as it comes in. */
  suspend fun download(url: String, take: suspend (ByteReadChannel) -> Unit) = reach {
    http.prepareGet(url) { timeout { requestTimeoutMillis = HttpTimeoutConfig.INFINITE_TIMEOUT_MS } }.execute { response ->
      if (!response.status.isSuccess()) throw problem(response.bodyAsText(), response.status.value)
      take(response.bodyAsChannel())
    }
  }

  private inline fun <reified T> told(value: T): JsonElement = json.encodeToJsonElement(value)

  // ---- this device ----------------------------------------------------------------------

  suspend fun access(): Access = ask(Get, "access")
  suspend fun pair(code: String, name: String): Paired = ask(Post, "pair", body = told(PairingRequest(code, name)))
  suspend fun devices(): List<PairedDevice> = ask(Get, "devices")
  suspend fun forget(device: String): Unit = ask(Delete, "devices", device)
  suspend fun beginPairing(): PairingCode = ask(Post, "devices/pairing")

  // ---- what changes by itself -----------------------------------------------------------

  suspend fun live(): WebSocketSession = reach {
    http.webSocketSession { url.takeFrom(url("live").replaceFirst("http", "ws")) }
  }

  suspend fun snapshot(): Snapshot = ask(Get, "snapshot")
  suspend fun status(): Status = ask(Get, "monitoring")
  suspend fun start(): Status = ask(Post, "monitoring/start")
  suspend fun stop(): Status = ask(Post, "monitoring/stop")
  suspend fun log(): String = ask(Get, "log")

  // ---- cameras --------------------------------------------------------------------------

  suspend fun searchCameras(): FoundCameras = ask(Post, "cameras/search")
  suspend fun connect(login: CameraLogin): CameraStream = ask(Post, "cameras/connect", body = told(login))
  suspend fun check(source: String): Check = ask(Post, "cameras/checks", body = told(CheckRequest(source)))
  fun checkPicture(check: String): String = url("cameras/checks", check, "picture.jpg")

  /** Adds a camera, or changes the one with this ID. */
  suspend fun save(camera: CameraChange, id: String?): Changed = save("cameras", id, told(camera))
  suspend fun removeCamera(id: String): Changed = ask(Delete, "cameras", id)
  suspend fun history(hours: Int): History = ask(Get, "cameras/history") { parameter("hours", hours) }

  private suspend fun save(what: String, id: String?, body: JsonElement): Changed =
    if (id == null) ask(Post, what, body = body) else ask(Put, what, id, body = body)

  // ---- what is looked for ---------------------------------------------------------------

  suspend fun save(detector: DetectorChange, id: String?): Changed = save("detectors", id, told(detector))
  suspend fun removeDetector(id: String): Changed = ask(Delete, "detectors", id)
  suspend fun choose(tasks: List<Task>): Changed = ask(Put, "tasks", body = told(tasks))

  suspend fun recognise(change: RecognitionChange): Changed = ask(Put, "recognition", body = told(change))
  suspend fun stopRecognising(kind: String): Changed = ask(Delete, "recognition", kind)
  suspend fun readOn(kind: String, cameras: List<String>): Changed =
    ask(Put, "recognition", kind, "reading", body = told(ReadingChange(cameras)))

  // ---- who is told ----------------------------------------------------------------------

  suspend fun phoneAlerts(): PhoneAlerts = ask(Get, "phone")

  /** Alerts this phone there. */
  suspend fun beginAlerts(here: Subscription): Changed = ask(Put, "phone", body = told(here))
  suspend fun endAlerts(): Changed = ask(Delete, "phone")

  /** Has these detectors alert the phones that take alerts, and no others. */
  suspend fun alertPhones(detectors: List<String>): Changed = ask(Put, "phone", "detectors", body = told(PhoneDetectors(detectors)))

  suspend fun beginTelegram(token: String, destination: ChatKind): PairingLink =
    ask(Post, "telegram/pairings", body = told(NewPairing(token, destination)))
  suspend fun pollTelegram(pairing: String): PairingState = ask(Post, "telegram/pairings", pairing, "poll")
  suspend fun cancelTelegram(pairing: String): Unit = ask(Delete, "telegram/pairings", pairing)
  suspend fun testTelegram(token: String, chat: String): Unit = ask(Post, "telegram/test", body = told(TestMessage(token, chat)))
  suspend fun save(recipient: RecipientChange, id: String?): Changed = save("recipients", id, told(recipient))
  suspend fun removeRecipient(id: String): Changed = ask(Delete, "recipients", id)

  suspend fun newAlarm(): Alarm = ask(Post, "alarm/topic")
  suspend fun testAlarm(alarm: NewAlarm): Unit = ask(Post, "alarm/test", body = told(alarm))
  suspend fun save(alarm: AlarmChange): Changed = ask(Put, "alarm", body = told(alarm))
  suspend fun removeAlarm(): Changed = ask(Delete, "alarm")

  suspend fun saveHeartbeat(url: String): Changed =
    ask(Put, "heartbeat", body = buildJsonObject { put("url", url) })
  suspend fun removeHeartbeat(): Changed = ask(Delete, "heartbeat")

  // ---- an AI that looks again -----------------------------------------------------------

  /** Asks the AI about a picture, which can take a minute or two. */
  suspend fun test(connection: NewConnection): Unit =
    ask(Post, "connections/test", body = told(connection)) { timeout { requestTimeoutMillis = 180_000 } }
  suspend fun save(connection: NewConnection, id: String?): Changed = save("connections", id, told(connection))
  suspend fun removeConnection(id: String): Changed = ask(Delete, "connections", id)

  // ---- Agrigate -------------------------------------------------------------------------

  suspend fun agrigate(): AgrigateState = ask(Get, "agrigate")
  suspend fun searchAgrigate(): List<FoundAgrigate> = ask(Post, "agrigate/search")
  suspend fun save(agrigate: AgrigateAt): Changed = ask(Put, "agrigate", body = told(agrigate))
  suspend fun removeAgrigate(): Changed = ask(Delete, "agrigate")

  /** Marks where the individuals of a place come out on a camera. */
  suspend fun mark(place: String, camera: String, at: Point): Changed = exit(place, camera, told(at))

  /** Has that found by what is seen there. */
  suspend fun find(place: String, camera: String): Changed = exit(place, camera, JsonPrimitive("auto"))

  /** They do not come out on this camera. */
  suspend fun unmark(place: String, camera: String): Changed = exit(place, camera, JsonNull)

  private suspend fun exit(place: String, camera: String, exit: JsonElement): Changed {
    val change = buildJsonObject {
      put("place", place)
      put("camera", camera)
      put("exit", exit)
    }
    return ask(Put, "agrigate/places", body = change)
  }

  // ---- individuals ----------------------------------------------------------------------

  suspend fun overview(kind: String): Overview = ask(Get, "individuals", kind)
  suspend fun names(kind: String): List<String> = ask(Get, "individuals", kind, "names")
  suspend fun facts(kind: String, name: String): Facts = ask(Get, "individuals", kind, "facts", name)
  suspend fun sighting(kind: String, id: String): SightingDetail = ask(Get, "individuals", kind, "sightings", id)
  suspend fun name(kind: String, naming: Naming): Named = ask(Post, "individuals", kind, "name", body = told(naming))
  suspend fun unname(kind: String, sightings: List<String>): Unit =
    ask(Post, "individuals", kind, "unname", body = told(Sightings(sightings)))

  /** Removes one individual, or everyone of the kind. */
  suspend fun removeIndividual(kind: String, name: String?): Unit =
    ask(Post, "individuals", kind, "remove", body = told(Removal(name)))

  fun picture(kind: String, sighting: String, picture: String = "crop-1.jpg"): String =
    url("individuals", kind, "sightings", sighting, picture)
  suspend fun countNamedPictures(): Int = ask<PictureCount>(Get, "named-pictures/count").pictures

  suspend fun floors(): List<Floor> = ask(Get, "maps")
  fun picture(floor: Floor): String =
    url("maps", floor.kind, floor.picture, query = mapOf("drawn" to floor.drawn.toString()))

  // ---- what asks for a person -----------------------------------------------------------

  suspend fun attention(): Attention = ask(Get, "attention")

  /** All there was about one of them, the latest first. */
  suspend fun attention(kind: String, name: String): List<Matter> = ask(Get, "attention", kind, name)
  suspend fun say(doing: Doing): Attention = ask(Put, "attention", body = told(doing))

  // ---- recordings -----------------------------------------------------------------------

  suspend fun categories(): List<Category> = ask(Get, "recordings/categories")
  suspend fun recordings(filter: Filter, after: String? = null, limit: Int = 30): Page = ask(Get, "recordings") {
    filter.asked().forEach { (name, value) -> parameter(name, value) }
    parameter("after", after)
    parameter("limit", limit)
  }
  suspend fun recording(id: String): Recording = ask(Get, "recordings", id)
  suspend fun recordingOf(event: String): Recording = ask(Get, "recordings", "event", event)

  /** Says whether the detector was right; null takes that back. */
  suspend fun review(recording: String, right: Boolean?): Recording =
    ask(Put, "recordings", recording, "review", body = buildJsonObject { put("right", right) })
  suspend fun removeRecording(id: String): Unit = ask(Delete, "recordings", id)
  fun media(recording: Recording, file: String): String = url("recordings", recording.id, "media", file)

  // ---- the computer it runs on ----------------------------------------------------------

  suspend fun storage(): Storage = ask(Get, "storage")
  suspend fun used(): Used = ask(Get, "storage/used")
  suspend fun recordingsBefore(day: LocalDate): Before = ask(Get, "storage/recordings") { parameter("day", day) }
  suspend fun remove(old: OldRemoval): Before = ask(Post, "storage/recordings/remove", body = told(old))
  suspend fun clearModels(): Unit = ask(Post, "storage/models/clear")

  suspend fun speak(language: String): Changed = ask(Put, "language", body = buildJsonObject { put("language", language) })

  suspend fun settings(): JsonObject = ask(Get, "settings")

  /** Replaces all settings, unless they changed since they were [opened]. */
  suspend fun replaceSettings(settings: JsonElement, opened: JsonObject): Changed {
    val change = buildJsonObject {
      put("settings", settings)
      put("opened", opened)
    }
    return ask(Put, "settings", body = change)
  }

  suspend fun restore(backup: ByteArray): Changed {
    val file = formData {
      append("file", backup, Headers.build { append(HttpHeaders.ContentDisposition, "filename=\"backup\"") })
    }
    return read(reach { http.submitFormWithBinaryData(url("settings/restore"), file) })
  }

  suspend fun recovery(): Recovery = ask(Get, "settings/recovery")
  suspend fun recover(): Changed = ask(Post, "settings/recover")

  // ---- the addresses of files to save ---------------------------------------------------

  val backup get() = url("settings/backup")
  val diagnostics get() = url("diagnostics")
  val namedPictures get() = url("named-pictures")

  /** The recordings that a filter lets through; with [photosOnly] without clips and boxes. */
  fun export(filter: Filter, photosOnly: Boolean): String =
    url("recordings/export", query = filter.asked() + ("photos_only" to photosOnly.toString()))
}
