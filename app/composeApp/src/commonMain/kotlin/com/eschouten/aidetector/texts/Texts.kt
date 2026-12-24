// The app's texts. The English ones stand in the code; those of the other languages are found by
// them, in composeResources/files/texts/<language>.json.
package com.eschouten.aidetector.texts

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import com.eschouten.aidetector.resources.Res
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive

/** By their own names, in the order they are offered. */
val LANGUAGES = mapOf(
  "en" to "English",
  "nl" to "Nederlands",
  "de" to "Deutsch",
  "fr" to "Français",
  "es" to "Español",
  "it" to "Italiano",
  "pt" to "Português",
  "pl" to "Polski",
  "ru" to "Русский",
  "uk" to "Українська",
  "tr" to "Türkçe",
  "zh" to "简体中文",
)

/** The texts of one language, by the English ones. What it lacks stays English. */
class Texts(val language: String, private val translated: Map<String, JsonElement>) {
  /** The words with `{name}` filled in for each value. */
  fun text(english: String, values: Array<out Pair<String, Any>>): String =
    filled(english, translated[english]?.jsonPrimitive?.content ?: english, values)

  /** The form that goes with a number, which is `{count}`. */
  fun counted(count: Int, one: String, many: String, values: Array<out Pair<String, Any>>): String {
    val forms = translated[many] as? JsonArray
    val form = forms?.get(minOf(form(language, count), forms.lastIndex))?.jsonPrimitive?.content
    return filled(many, form ?: if (count == 1) one else many, arrayOf("count" to count, *values))
  }

  private fun filled(english: String, text: String, values: Array<out Pair<String, Any>>): String {
    val all = values.fold(text) { filled, (name, value) -> filled.replace("{$name}", value.toString()) }
    // The word for a kind has no capital of its own, which the sentences that begin with it need.
    return if (text.startsWith('{') && (english.first().isUpperCase() || begins.any(english::startsWith))) capital(all) else all
  }

  private val begins = listOf("{many}", "{count}")

  fun capital(text: String): String =
    if (language == "tr" && text.startsWith('i')) "İ" + text.drop(1) else text.replaceFirstChar(Char::uppercase)
}

/** Which form of a word goes with a number: the first is for one. */
internal fun form(language: String, count: Int): Int {
  val last = count % 10
  val teen = count % 100 in 11..14
  return when (language) {
    "zh", "tr" -> 0
    "fr", "pt" -> if (count < 2) 0 else 1
    "ru", "uk" -> if (last == 1 && !teen) 0 else if (last in 2..4 && !teen) 1 else 2
    "pl" -> if (count == 1) 0 else if (last in 2..4 && !teen) 1 else 2
    else -> if (count == 1) 0 else 1
  }
}

/** The language on the screen. Whoever shows a text shows it anew when this changes. */
var texts by mutableStateOf(Texts("en", emptyMap()))
  private set

/** The texts in the code, in the language on the screen. */
fun t(english: String, vararg values: Pair<String, Any>): String = texts.text(english, values)

fun counted(count: Int, one: String, many: String, vararg values: Pair<String, Any>): String =
  texts.counted(count, one, many, values)

fun capital(text: String): String = texts.capital(text)

suspend fun speak(language: String) {
  if (language == texts.language) return
  val translated: JsonObject =
    if (language == "en") JsonObject(emptyMap())
    else Json.parseToJsonElement(Res.readBytes("files/texts/$language.json").decodeToString()).jsonObject
  texts = Texts(language, translated)
}

/** The first of a device's languages that the app has. */
fun spoken(preferred: List<String>): String =
  preferred.map { it.substringBefore('-').substringBefore('_').lowercase() }.firstOrNull(LANGUAGES::containsKey) ?: "en"
