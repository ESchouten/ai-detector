package com.eschouten.aidetector.api

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.io.File

/** The files that the app shares with the detector and the installers. */
val repository = File(System.getProperty("repository"))

/** The server's API as config/api.schema.json describes it. */
object Described {
  private val all = json.parseToJsonElement(repository.resolve("config/api.schema.json").readText()).jsonObject
  val models = all.getValue("components").jsonObject.getValue("schemas").jsonObject

  class Operation(val method: String, val path: String, private val about: JsonObject) {
    private fun pattern(value: String) = Regex(path.replace(Regex("""\{\w+}"""), value))

    val queries = about["parameters"]?.jsonArray.orEmpty().map { it.jsonObject }
      .filter { it.getValue("in").jsonPrimitive.content == "query" }.map { it.getValue("name").jsonPrimitive.content }

    /** What it is to be sent as JSON. */
    val body: JsonObject? get() = schema(about["requestBody"])

    /** What it answers as JSON. */
    val answer: JsonObject? get() = schema(about.getValue("responses").jsonObject["200"])

    fun isAt(method: String, path: String, value: String) = method == this.method && pattern(value).matches(path)

    private fun schema(content: JsonElement?) =
      content?.jsonObject?.get("content")?.jsonObject?.get("application/json")?.jsonObject?.get("schema")?.jsonObject

    override fun toString() = "$method $path"
  }

  val operations = all.getValue("paths").jsonObject.flatMap { (path, methods) ->
    methods.jsonObject.map { (method, about) -> Operation(method.uppercase(), path, about.jsonObject) }
  }

  /** The ID of a recording has slashes in it, which the description does not tell. */
  fun operation(method: String, path: String): Operation? =
    operations.find { it.isAt(method, path, "[^/]+") } ?: operations.find { it.isAt(method, path, ".+") }

  /** One of the values that a schema allows. The [variant] says which: the first has as little in it
   *  as there can be, and those after it have everything, with each of the choices in turn. */
  fun example(schema: JsonObject, variant: Int): JsonElement {
    val one = { of: JsonElement -> example(of.jsonObject, variant) }
    schema["\$ref"]?.let { return one(models.getValue(it.jsonPrimitive.content.substringAfterLast('/'))) }
    schema["const"]?.let { return it }
    schema["enum"]?.jsonArray?.let { return it[variant % it.size] }
    schema["anyOf"]?.jsonArray?.let { return example(it[variant % it.size].jsonObject, variant / it.size) }
    schema["prefixItems"]?.jsonArray?.let { return JsonArray(it.map(one)) }
    return when (schema["type"]?.jsonPrimitive?.content) {
      "object" -> {
        val required = schema["required"]?.jsonArray.orEmpty().map { it.jsonPrimitive.content }
        val fields = schema["properties"]?.jsonObject.orEmpty().filter { (name, its) -> variant > 0 || name in required || "const" in its.jsonObject }.mapValues { one(it.value) }
        val more = (schema["additionalProperties"] as? JsonObject)?.takeIf { variant > 0 }?.let { mapOf("another" to one(it)) }
        JsonObject(fields + more.orEmpty())
      }
      "array" -> {
        val least = schema["minItems"]?.jsonPrimitive?.int ?: 0
        JsonArray(List(if (variant > 0) maxOf(least, 1) else least) { one(schema.getValue("items")) })
      }
      "string" -> JsonPrimitive(
        when (schema["format"]?.jsonPrimitive?.content) {
          "date" -> "2026-12-23"
          "date-time" -> "2026-12-23T14:05:00.25Z"
          "date-time-local" -> "2026-12-23T14:05:00.25"
          else -> "text"
        },
      )
      "integer" -> JsonPrimitive(1)
      "number" -> JsonPrimitive(1.5)
      "boolean" -> JsonPrimitive(variant % 2 == 0)
      "null" -> JsonNull
      else -> JsonPrimitive("anything")
    }
  }
}
