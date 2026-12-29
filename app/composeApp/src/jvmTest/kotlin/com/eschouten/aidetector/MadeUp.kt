package com.eschouten.aidetector

import com.eschouten.aidetector.api.Access
import com.eschouten.aidetector.api.Api
import com.eschouten.aidetector.api.Changed
import com.eschouten.aidetector.api.Described
import com.eschouten.aidetector.api.LiveFrame
import com.eschouten.aidetector.api.LiveMessage
import com.eschouten.aidetector.api.Looking
import com.eschouten.aidetector.api.Problem
import com.eschouten.aidetector.api.Revisions
import com.eschouten.aidetector.api.RevisionsTold
import com.eschouten.aidetector.api.Snapshot
import com.eschouten.aidetector.api.Status
import com.eschouten.aidetector.api.StatusTold
import com.eschouten.aidetector.api.Trouble
import com.eschouten.aidetector.api.json
import com.eschouten.aidetector.app.Push
import com.eschouten.aidetector.ui.HomeScreen
import com.eschouten.aidetector.ui.Nearby
import com.eschouten.aidetector.ui.NewerApp
import com.eschouten.aidetector.ui.Platform
import io.ktor.http.ContentType
import io.ktor.http.HttpStatusCode
import io.ktor.http.decodeURLPart
import io.ktor.server.application.ApplicationCall
import io.ktor.server.application.install
import io.ktor.server.cio.CIO
import io.ktor.server.engine.EmbeddedServer
import io.ktor.server.engine.embeddedServer
import io.ktor.server.request.httpMethod
import io.ktor.server.request.path
import io.ktor.server.request.receiveText
import io.ktor.server.response.respond
import io.ktor.server.response.respondText
import io.ktor.server.routing.route
import io.ktor.server.routing.routing
import io.ktor.server.websocket.WebSockets
import io.ktor.server.websocket.webSocket
import io.ktor.websocket.Frame
import io.ktor.websocket.WebSocketSession
import io.ktor.websocket.readText
import io.ktor.websocket.send
import java.awt.image.BufferedImage
import java.io.ByteArrayOutputStream
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CopyOnWriteArrayList
import javax.imageio.ImageIO
import kotlinx.coroutines.flow.emptyFlow
import kotlinx.coroutines.runBlocking

/** What every camera shows. */
private val GRAY = ByteArrayOutputStream().also { ImageIO.write(BufferedImage(1000, 600, BufferedImage.TYPE_BYTE_GRAY), "jpeg", it) }.toByteArray()

/** An installation whose server answers what a test says, and otherwise as little as the API's
 *  description allows. */
class MadeUp : AutoCloseable {
  /** What the app asked for, such as `PUT cameras/barn`. */
  data class Asked(val call: String, val body: String, val key: String?)

  @Volatile
  var snapshot = Snapshot(
    language = "en", chosen = true, cameras = emptyList(), detectors = emptyList(), phones = emptyList(), recipients = emptyList(), alarm = null,
    connections = emptyList(), googleModels = listOf("gemini/best", "gemini/next"), kinds = emptyList(), agrigate = null, heartbeat = null, detectorPresets = emptyList(),
    identityPresets = emptyList(), tasks = emptyList(), trouble = null,
  )

  @Volatile
  var status = Status(Status.State.Paused, on = false)
  val asked = CopyOnWriteArrayList<Asked>()
  private val answers = ConcurrentHashMap<String, (Asked) -> Pair<HttpStatusCode, String>>()
  private val listening = ConcurrentHashMap.newKeySet<WebSocketSession>()

  /** What was found last on each camera, for who comes to look at it. */
  private val found = ConcurrentHashMap<String, LiveFrame>()
  var port = 0
    private set
  private var running: EmbeddedServer<*, *>? = null
  val address get() = "http://127.0.0.1:$port"

  init {
    answer("GET access") { Access(Access.Device.Local, "2.0.0", preview = false) }
    answer("GET snapshot") { snapshot }
    answer("GET monitoring") { status }
    start()
  }

  fun start() {
    running = embeddedServer(CIO, port = port) {
      install(WebSockets)
      routing {
        webSocket("/api/v1/live") {
          listening += this
          try {
            send(json.encodeToString<LiveMessage>(StatusTold(status)))
            for (asked in incoming) {
              val looking = json.decodeFromString<Looking>((asked as Frame.Text).readText())
              looking.pictures.forEach { send("$it\n".encodeToByteArray() + GRAY) }
              looking.frames.mapNotNull(found::get).forEach { send(json.encodeToString<LiveMessage>(it)) }
            }
          } finally {
            listening -= this
          }
        }
        route("{...}") { handle { answer(call) } }
      }
    }.start()
    port = runBlocking { running!!.engine.resolvedConnectors().single().port }
  }

  fun stop() {
    running?.stop(0, 0)
    listening.clear()
  }

  override fun close() = stop()

  /** Answers [call] with what [make] gives, or with the problem that it throws. */
  inline fun <reified T> answer(call: String, crossinline make: (Asked) -> T) = answerText(call) { json.encodeToString(make(it)) }

  fun answerText(call: String, make: (Asked) -> String) {
    answers[call] = {
      try {
        HttpStatusCode.OK to make(it)
      } catch (told: Problem) {
        HttpStatusCode.BadRequest to json.encodeToString(Trouble(told.code))
      }
    }
  }

  fun refuse(call: String, code: String) = answerText(call) { throw Problem(code) }

  /** Tells it to every app that is open. */
  fun tell(message: LiveMessage) = runBlocking {
    if (message is LiveFrame) found[message.camera] = message
    listening.forEach { it.send(json.encodeToString(message)) }
  }

  /** Goes on with other settings, as after somebody changed them elsewhere. */
  fun change(to: Snapshot) {
    snapshot = to
    tell(RevisionsTold(Revisions("${to.hashCode()}", "", "")))
  }

  private suspend fun answer(call: ApplicationCall) {
    val request = Asked(
      "${call.request.httpMethod.value} ${call.request.path().decodeURLPart().removePrefix("/api/v1/")}", call.receiveText(),
      call.request.headers["Authorization"]?.removePrefix("Bearer "),
    )
    asked += request
    val made = answers[request.call]
    if (made != null) {
      val (status, text) = made(request)
      return call.respondText(text, ContentType.Application.Json, status)
    }
    val operation = Described.operation(call.request.httpMethod.value, call.request.path()) ?: return call.respond(HttpStatusCode.NotFound)
    val described = operation.answer ?: return call.respond(HttpStatusCode.NoContent)
    val changed = described["\$ref"].toString().endsWith("/Changed\"")
    call.respondText(
      if (changed) json.encodeToString(Changed(null, snapshot)) else Described.example(described, 0).toString(), ContentType.Application.Json,
    )
  }
}

/** A device to show the app on, which remembers what the app did with it. */
class Device(private val picked: ByteArray? = null) : Platform {
  val saved = CopyOnWriteArrayList<String>()
  val opened = CopyOnWriteArrayList<String>()
  private val kept = ConcurrentHashMap<String, String>()
  override val deviceName = "Phone"
  override val languages = listOf("en")
  override var scan: (suspend () -> String?)? = null
  override var nearby = emptyFlow<Nearby>()
  override var push: Push? = null
  override var newerApp: NewerApp? = null
  override var homeScreen: HomeScreen? = null

  override fun open(url: String) {
    opened += url
  }

  override suspend fun save(api: Api, url: String, name: String) {
    saved += name
  }

  override suspend fun pick(vararg extensions: String) = picked
  override fun copy(text: String) = Unit
  override fun kept(name: String) = kept[name]
  override fun keep(name: String, value: String?) {
    if (value == null) kept -= name else kept[name] = value
  }
}
