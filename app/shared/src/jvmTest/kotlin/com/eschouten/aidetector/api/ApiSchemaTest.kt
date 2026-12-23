package com.eschouten.aidetector.api

import kotlinx.serialization.KSerializer
import kotlinx.serialization.descriptors.SerialDescriptor
import kotlinx.serialization.descriptors.SerialKind
import kotlinx.serialization.descriptors.StructureKind
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonNamingStrategy
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * The app's types say what the server's API description (config/api.schema.json) says: each
 * field of a type is one of its model, a field the app cannot do without is one the server always
 * gives, and each choice is one of its values.
 */
class ApiSchemaTest {
  private val models = ApiJson.parseToJsonElement(File(System.getProperty("apiSchema")).readText())
    .jsonObject.getValue("components").jsonObject.getValue("schemas").jsonObject

  /** What the live socket says, which the API's description does not hold. */
  private val socket = setOf("Looking", "LiveIdentity", "LiveBox", "LiveImage", "LiveFrame", "FactKind")

  @Test
  fun everyTypeIsOneOfTheApi() {
    val found = serializers().filterKeys { it !in socket }
    assertTrue(found.size > 60, "found only ${found.size} types")
    val problems = found.flatMap { (name, descriptor) ->
      val model = models[name]?.jsonObject ?: return@flatMap listOf("$name is not in the API")
      val properties = model["properties"]?.jsonObject ?: JsonObject(emptyMap())
      val required = (model["required"] as? JsonArray)?.map { it.jsonPrimitive.content }.orEmpty().toSet()
      (0 until descriptor.elementsCount).mapNotNull { index ->
        val field = JsonNamingStrategy.SnakeCase.serialNameForJson(descriptor, index, descriptor.getElementName(index))
        val element = descriptor.getElementDescriptor(index)
        val needed = !descriptor.isElementOptional(index) && !element.isNullable
        val property = properties[field]?.jsonObject
        when {
          property == null -> "$name.$field is not in the API"
          needed && field !in required -> "$name.$field may be left out by the server: give it a default or make it nullable"
          element.kind == SerialKind.ENUM -> {
            val own = (0 until element.elementsCount).map(element::getElementName).toSet()
            val api = choices(property)
            if (own == api) null else "$name.$field has $own, the API $api"
          }
          else -> null
        }
      }
    }
    assertEquals(emptyList(), problems)
  }

  /** The values a property of the API may take, whether written in place or as a model of its own. */
  private fun choices(property: JsonObject): Set<String> {
    property["enum"]?.let { values -> return values.jsonArray.map { it.jsonPrimitive.content }.toSet() }
    property["\$ref"]?.let { return choices(models.getValue(it.jsonPrimitive.content.substringAfterLast('/')).jsonObject) }
    return property["anyOf"]?.jsonArray.orEmpty().flatMap { choices(it.jsonObject) }.toSet()
  }

  /** Every serializable type of this package, by the name the API gives it. */
  private fun serializers(): Map<String, SerialDescriptor> {
    val built = File(PairingCode::class.java.protectionDomain.codeSource.location.toURI())
    val prefix = "com/eschouten/aidetector/api/"
    val names = if (built.isFile) java.util.jar.JarFile(built).use { jar -> jar.entries().toList().map { it.name } }
    else built.resolve(prefix).list().orEmpty().map { prefix + it }
    val classes = names.filter { it.startsWith(prefix) && it.endsWith(".class") && "$" !in it && "/" !in it.removePrefix(prefix) }
      .map { Class.forName(it.removeSuffix(".class").replace('/', '.')) }
    return classes.mapNotNull { type ->
      val companion = type.declaredFields.firstOrNull { it.name == "Companion" } ?: return@mapNotNull null
      val serializer = runCatching {
        companion.type.getMethod("serializer").invoke(companion.get(null)) as KSerializer<*>
      }.getOrNull() ?: return@mapNotNull null
      val descriptor = serializer.descriptor
      if (descriptor.kind != StructureKind.CLASS) return@mapNotNull null
      descriptor.serialName.substringAfterLast('.') to descriptor
    }.toMap()
  }

}
