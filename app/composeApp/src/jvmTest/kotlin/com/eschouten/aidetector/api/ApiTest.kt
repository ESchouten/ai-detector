package com.eschouten.aidetector.api

import io.github.optimumcode.json.schema.JsonSchema
import io.github.optimumcode.json.schema.ValidationError
import io.ktor.http.ContentType
import io.ktor.http.HttpStatusCode
import io.ktor.server.application.ApplicationCall
import io.ktor.server.cio.CIO
import io.ktor.server.engine.embeddedServer
import io.ktor.server.request.httpMethod
import io.ktor.server.request.path
import io.ktor.server.request.receiveText
import io.ktor.server.response.respond
import io.ktor.server.response.respondText
import io.ktor.server.routing.route
import io.ktor.server.routing.routing
import java.util.Collections
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlinx.coroutines.runBlocking
import kotlinx.datetime.LocalDate
import kotlinx.datetime.LocalDateTime
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put

/** Every call of the app is one that the server describes, which says that what it is sent is right,
 *  and the app understands all that it may answer. */
class ApiTest {
  /** Enough for each choice there is within an answer. */
  private val variants = 0..24
  private var variant = 0
  private val wrong: MutableList<String> = Collections.synchronizedList(mutableListOf())
  private val asked: MutableSet<Described.Operation> = Collections.synchronizedSet(mutableSetOf())

  @Test
  fun everyCallIsOneOfTheServerAndEveryAnswerIsUnderstood() = runBlocking {
    val server = embeddedServer(CIO, port = 0) { routing { route("{...}") { handle { answer(call) } } } }.start()
    try {
      Api(Server("http://127.0.0.1:${server.engine.resolvedConnectors().single().port}")).use { api ->
        for (each in variants) {
          variant = each
          api.askEverything()
        }
        api.files().forEach { url -> api.download(url) {} }
      }
    } finally {
      server.stop(0, 0)
    }
    assertEquals(emptyList(), wrong)
    assertEquals(emptyList(), Described.operations.filterNot(asked::contains).map { "$it is never asked" })
  }

  @Test
  fun everyLiveMessageIsUnderstood() {
    for (model in listOf("LiveFrame", "Cleared", "StatusTold", "RevisionsTold")) for (variant in variants) {
      val message = Described.example(Described.models.getValue(model) as JsonObject, variant)
      assertEquals(model, json.decodeFromJsonElement(LiveMessage.serializer(), message)::class.simpleName)
    }
    assertEquals(emptyList(), problems(Looking(setOf("barn"), emptySet()).let { json.encodeToString(it) }, reference("Looking")))
  }

  @Test
  fun everyMessageToAPhoneIsUnderstood() {
    for (model in listOf("PhoneAlert", "PhoneClip", "PhoneNotice")) for (variant in variants) {
      val message = Described.example(Described.models.getValue(model) as JsonObject, variant)
      assertEquals(model, json.decodeFromJsonElement(PhoneMessage.serializer(), message)::class.simpleName)
    }
  }

  private suspend fun answer(call: ApplicationCall) {
    val (method, path) = call.request.httpMethod.value to call.request.path()
    val operation = Described.operation(method, path)
      ?: return call.respond(HttpStatusCode.NotFound).also { wrong += "There is no $method $path" }
    asked += operation
    (call.request.queryParameters.names() - operation.queries.toSet()).forEach { wrong += "$operation has no $it" }
    operation.body?.let { schema -> wrong += problems(call.receiveText(), schema).map { "$operation: $it" } }
    val answer = operation.answer ?: return call.respond(HttpStatusCode.NoContent)
    call.respondText(Described.example(answer, variant).toString(), ContentType.Application.Json)
  }

  private fun reference(model: String) = buildJsonObject { put("\$ref", "#/components/schemas/$model") }

  private fun problems(body: String, schema: JsonObject): List<String> {
    val whole = JsonObject(schema + ("\$defs" to Described.models)).toString().replace("#/components/schemas/", "#/\$defs/")
    val found = mutableListOf<ValidationError>()
    JsonSchema.fromDefinition(whole).validate(json.parseToJsonElement(body), found::add)
    return found.map { "${it.objectPath}: ${it.message}" }
  }

  private fun Api.files() = listOf(
    checkPicture("1"),
    picture("cow", "sighting"),
    media(Recording("cows/approved/1", "cows", Stage.Right, LocalDateTime(2026, 12, 23, 14, 5), 1.0, 1.0, emptyMap(), media = emptyList()), "best.jpg"),
    picture(Floor("cow", "map.webp", 1.0, 1.0, 1.0, 1.0, 1.0, emptyMap())),
    export(Filter(), photosOnly = true),
    namedPictures,
    diagnostics,
    backup,
  )

  private suspend fun Api.askEverything() {
    access()
    pair("123456", "Phone")
    devices()
    forget("1")
    beginPairing()

    snapshot()
    status()
    start()
    stop()

    searchCameras()
    connect(CameraLogin("192.168.1.20", "admin", "secret", "1"))
    check("rtsp://192.168.1.20/stream")
    val camera = CameraChange("Barn", "rtsp://192.168.1.20/stream", Onvif("192.168.1.20", "1"), "1")
    save(camera, null)
    save(camera, "barn")
    removeCamera("barn")
    history(24)

    val watched = mapOf("barn" to Watched(), "pen" to Watched(listOf(Point(0.0, 0.0), Point(1.0, 0.0), Point(1.0, 1.0))))
    val detector = DetectorChange("Heat", PresetChoice("cow-catcher", "low-power", false), watched, listOf("me"), alarm = true, app = true, "ai", setOf("calf"))
    save(detector, null)
    save(detector, "heat")
    removeDetector("heat")
    choose(listOf(Task("cow", "cow-catcher", listOf("barn")), Task("cow", null, emptyList())))
    recognise(RecognitionChange(PresetChoice("cow"), watched))
    readOn("cow", listOf("barn"))
    stopRecognising("cow")

    phoneAlerts()
    beginAlerts(Subscription("https://push.example/1", "A".repeat(87), "A".repeat(22)))
    alertPhones(listOf("heat"))
    endAlerts()
    beginTelegram("token", ChatKind.Group)
    pollTelegram("1")
    cancelTelegram("1")
    testTelegram("token", "1")
    val chat = RecipientChange(NewRecipient("Me", "token", "1", QuietHours("22:00", "06:00")), listOf("heat"), true)
    save(chat, null)
    save(chat, "me")
    removeRecipient("me")
    newAlarm()
    testAlarm(NewAlarm("topic", true))
    save(AlarmChange(NewAlarm("topic", true), listOf("heat")))
    removeAlarm()
    saveHeartbeat("https://health.example/ping")
    removeHeartbeat()

    val ai = NewConnection("Mine", listOf("gemini/gemini-flash-latest"), "key", "https://ai.example/v1", mapOf("X-Name" to "value"))
    test(ai)
    save(ai, null)
    save(ai, "ai")
    removeConnection("ai")

    agrigate()
    searchAgrigate()
    save(AgrigateAt("http://192.168.1.30:8099", "token"))
    mark("Robot 1", "barn", Point(0.5, 0.5))
    find("Robot 1", "barn")
    unmark("Robot 1", "barn")
    removeAgrigate()

    overview("cow")
    names("cow")
    facts("cow", "412")
    sighting("cow", "sighting")
    val sightings = listOf("0".repeat(32))
    name("cow", Naming(sightings, "412", true))
    unname("cow", sightings)
    removeIndividual("cow", "412")
    removeIndividual("cow", null)
    countNamedPictures()
    floors()

    attention()
    attention("cow", "412")
    say(Doing(listOf("cows/approved/1"), Doing.What.Right))
    say(Doing(listOf("cows/approved/1"), null))

    categories()
    val day = LocalDate(2026, 12, 23)
    recordings(Filter("cows", Stage.Right, "barn", "cow", "412", day, day), after = "cows/approved/1")
    recording("cows/approved/1")
    recordingOf("0".repeat(32))
    review("cows/approved/1", true)
    review("cows/approved/1", null)
    removeRecording("cows/approved/1")

    storage()
    used()
    recordingsBefore(day)
    remove(OldRemoval(day, "these"))
    clearModels()
    speak("nl")
    log()

    replaceSettings(settings(), settings())
    restore(ByteArray(3))
    recovery()
    recover()
  }
}
