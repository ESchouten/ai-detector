package com.eschouten.aidetector.api

import io.ktor.client.HttpClient
import io.ktor.client.plugins.HttpTimeout
import io.ktor.client.plugins.websocket.WebSockets
import io.ktor.client.plugins.websocket.webSocket
import io.ktor.client.request.HttpRequestBuilder
import io.ktor.client.request.forms.formData
import io.ktor.client.request.forms.submitFormWithBinaryData
import io.ktor.client.request.header
import io.ktor.client.request.parameter
import io.ktor.client.request.request
import io.ktor.client.request.setBody
import io.ktor.client.statement.HttpResponse
import io.ktor.client.statement.bodyAsBytes
import io.ktor.client.statement.bodyAsText
import io.ktor.http.ContentType
import io.ktor.http.Headers
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpMethod
import io.ktor.http.URLBuilder
import io.ktor.http.URLProtocol
import io.ktor.http.contentType
import io.ktor.http.encodeURLPathPart
import io.ktor.http.isSuccess
import io.ktor.http.takeFrom
import io.ktor.websocket.Frame
import io.ktor.websocket.readBytes
import io.ktor.websocket.readText
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.launch
import kotlinx.serialization.KSerializer
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNamingStrategy
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.serializer

/** The API's JSON: snake_case on the wire, and what a newer server adds is left alone. */
val ApiJson = Json {
  namingStrategy = JsonNamingStrategy.SnakeCase
  ignoreUnknownKeys = true
  explicitNulls = false
  encodeDefaults = true
}

/** What the server refused, as its code and what the words need; `unreachable` when it did not answer. */
class ApiProblem(val code: String, val params: Map<String, JsonElement> = emptyMap(), val status: Int = 0) :
  Exception(code) {
  fun param(name: String): String? = params[name]?.jsonPrimitive?.content
}

/** Where a server answers and how this device shows who it is: on its own computer nothing, else
 *  the key it got when it was paired. In a browser the page's own address and its cookie. */
data class ServerAddress(val url: String, val key: String? = null)

/** Something that changes by itself, from the live socket. */
sealed interface LiveEvent {
  /** The newest picture of a camera; null while it shows nothing. */
  class Picture(val camera: String, val jpeg: ByteArray?) : LiveEvent
  data class Found(val frame: LiveFrame) : LiveEvent
  data class Cleared(val camera: String) : LiveEvent
  data class Status(val status: RuntimeStatus) : LiveEvent
}

/** The server's API, under /api/v1. Each call answers or throws an [ApiProblem]. */
class Api(val address: ServerAddress, engine: HttpClient = httpClient()) {
  private val http = engine.config {
    install(WebSockets)
    install(HttpTimeout) { connectTimeoutMillis = 10_000 }
    expectSuccess = false
  }

  fun url(path: String): String = address.url.trimEnd('/') + "/api/v1" + path

  /** A path part as the server reads it back, such as a recording's timestamp. */
  fun part(value: String): String = value.encodeURLPathPart()

  private fun HttpRequestBuilder.auth() {
    address.key?.let { header(HttpHeaders.Authorization, "Bearer $it") }
  }

  suspend fun send(method: HttpMethod, path: String, body: Any? = null, serializer: KSerializer<Any>? = null,
                   query: Map<String, Any?> = emptyMap()): HttpResponse {
    val response = try {
      http.request(url(path)) {
        this.method = method
        auth()
        query.forEach { (key, value) -> if (value != null) parameter(key, value) }
        if (body != null) {
          contentType(ContentType.Application.Json)
          setBody(if (body is JsonElement) body.toString() else ApiJson.encodeToString(serializer!!, body))
        }
      }
    } catch (error: Exception) {
      if (error is kotlinx.coroutines.CancellationException) throw error
      throw ApiProblem("unreachable")
    }
    if (!response.status.isSuccess()) throw problemOf(response)
    return response
  }

  suspend inline fun <reified T> get(path: String, query: Map<String, Any?> = emptyMap()): T =
    read(send(HttpMethod.Get, path, query = query))

  suspend inline fun <reified B : Any, reified T> post(path: String, body: B): T =
    read(send(HttpMethod.Post, path, body, serializerOf<B>()))

  suspend inline fun <reified B : Any, reified T> put(path: String, body: B): T =
    read(send(HttpMethod.Put, path, body, serializerOf<B>()))

  suspend fun delete(path: String) { send(HttpMethod.Delete, path) }

  suspend fun post(path: String) { send(HttpMethod.Post, path) }

  suspend inline fun <reified B : Any> putOnly(path: String, body: B) {
    send(HttpMethod.Put, path, body, serializerOf<B>())
  }

  suspend inline fun <reified B : Any> postOnly(path: String, body: B) {
    send(HttpMethod.Post, path, body, serializerOf<B>())
  }

  @Suppress("UNCHECKED_CAST")
  inline fun <reified B> serializerOf(): KSerializer<Any> = serializer<B>() as KSerializer<Any>

  suspend inline fun <reified T> read(response: HttpResponse): T {
    val text = response.bodyAsText()
    if (T::class == Unit::class) return Unit as T
    return try {
      ApiJson.decodeFromString(serializer<T>(), text)
    } catch (_: kotlinx.serialization.SerializationException) {
      // A server of another version than this app.
      throw ApiProblem("unexpected_answer")
    }
  }

  suspend fun bytes(path: String, query: Map<String, Any?> = emptyMap()): ByteArray =
    send(HttpMethod.Get, path, query = query).bodyAsBytes()

  suspend fun upload(path: String, name: String, file: ByteArray) {
    val response = try {
      http.submitFormWithBinaryData(url(path), formData {
        append("file", file, Headers.build {
          append(HttpHeaders.ContentDisposition, "filename=\"$name\"")
          append(HttpHeaders.ContentType, "application/octet-stream")
        })
      }) { auth() }
    } catch (error: Exception) {
      if (error is kotlinx.coroutines.CancellationException) throw error
      throw ApiProblem("unreachable")
    }
    if (!response.status.isSuccess()) throw problemOf(response)
  }

  private suspend fun problemOf(response: HttpResponse): ApiProblem {
    val body = runCatching { ApiJson.parseToJsonElement(response.bodyAsText()).jsonObject }.getOrNull()
    val code = body?.get("code")?.jsonPrimitive?.content
    val params = (body?.get("params") as? JsonObject).orEmpty()
    return ApiProblem(code ?: "status_${response.status.value}", params, response.status.value)
  }

  /** The live socket: what is looked at goes up whenever [looking] changes, and what changes by
   *  itself comes down, until the flow is no longer collected. */
  fun live(looking: MutableStateFlow<Looking>): Flow<LiveEvent> = callbackFlow {
    val socket = URLBuilder().takeFrom(url("/live")).apply {
      protocol = if (protocol == URLProtocol.HTTPS) URLProtocol.WSS else URLProtocol.WS
    }.buildString()
    http.webSocket(socket, request = { auth() }) {
      val sender = launch {
        looking.collectLatest { outgoing.send(Frame.Text(ApiJson.encodeToString(Looking.serializer(), it))) }
      }
      for (frame in incoming) {
        when (frame) {
          is Frame.Binary -> {
            val data = frame.readBytes()
            val newline = data.indexOf('\n'.code.toByte())
            if (newline < 0) continue
            val jpeg = data.copyOfRange(newline + 1, data.size)
            send(LiveEvent.Picture(data.copyOfRange(0, newline).decodeToString(), jpeg.takeIf { it.isNotEmpty() }))
          }
          is Frame.Text -> liveMessage(frame.readText())?.let { send(it) }
          else -> {}
        }
      }
      sender.cancel()
      val reason = closeReason.await()
      if (reason?.code?.toInt() == 4401) throw ApiProblem("pair_first", status = 401)
    }
    close()
    awaitClose()
  }

  private fun liveMessage(text: String): LiveEvent? {
    val message = ApiJson.parseToJsonElement(text).jsonObject
    return when (message["type"]?.jsonPrimitive?.content) {
      "frame" -> LiveEvent.Found(ApiJson.decodeFromJsonElement(LiveFrame.serializer(), message))
      "cleared" -> LiveEvent.Cleared(message.getValue("camera").jsonPrimitive.content)
      "status" -> LiveEvent.Status(ApiJson.decodeFromJsonElement(RuntimeStatus.serializer(), message.getValue("status")))
      else -> null
    }
  }

  fun close() = http.close()
}

expect fun httpClient(): HttpClient
