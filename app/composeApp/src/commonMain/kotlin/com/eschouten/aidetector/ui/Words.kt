package com.eschouten.aidetector.ui

import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.staticCompositionLocalOf
import com.eschouten.aidetector.ui.resources.Res
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive

/** The twelve languages of the app, as the server's settings name them. */
val LANGUAGES = listOf("en", "nl", "de", "fr", "es", "it", "pt", "pl", "ru", "uk", "tr", "zh")

/** Each language in its own words, for choosing one. */
val LANGUAGE_NAMES = mapOf(
  "en" to "English", "nl" to "Nederlands", "de" to "Deutsch", "fr" to "Français", "es" to "Español",
  "it" to "Italiano", "pt" to "Português", "pl" to "Polski", "ru" to "Русский", "uk" to "Українська",
  "tr" to "Türkçe", "zh" to "中文",
)

/** A language of the app for one a device asks for: a regional one as its own, else English. */
fun languageOf(asked: String?): String = asked.orEmpty().replace('_', '-').substringBefore('-').lowercase()
  .takeIf { it in LANGUAGES } ?: "en"

/**
 * The words of the app. Each text is written in English where it is used, under a key:
 * `w("live.empty", "No cameras yet")`. Translations are in files/words/<language>.json by key;
 * WordsTest checks that each language has every key, with the same blanks to fill.
 */
class Words(val language: String, private val texts: JsonObject = JsonObject(emptyMap())) {
  /** A text, with its blanks such as {name} filled. */
  operator fun invoke(key: String, english: String, vararg values: Pair<String, Any?>): String =
    fill((texts[key] as? JsonPrimitive)?.content ?: english, values)

  /** A text that depends on a number {n}, in the plural forms the language has. */
  fun count(key: String, n: Int, one: String, other: String, vararg values: Pair<String, Any?>): String {
    val forms = texts[key] as? JsonObject
    val form = plural(language, n)
    val text = forms?.get(form)?.jsonPrimitive?.content ?: forms?.get("other")?.jsonPrimitive?.content
      ?: if (n == 1) one else other
    return fill(text, arrayOf("n" to n, *values))
  }

  private fun fill(text: String, values: Array<out Pair<String, Any?>>): String =
    values.fold(text) { filled, (name, value) -> filled.replace("{$name}", value?.toString().orEmpty()) }
}

/** The CLDR plural form of a whole number in a language. */
fun plural(language: String, n: Int): String = when (language) {
  "zh" -> "other"
  "fr" -> if (n == 0 || n == 1) "one" else "other"
  "pl" -> when {
    n == 1 -> "one"
    n % 10 in 2..4 && n % 100 !in 12..14 -> "few"
    else -> "many"
  }
  "ru", "uk" -> when {
    n % 10 == 1 && n % 100 != 11 -> "one"
    n % 10 in 2..4 && n % 100 !in 12..14 -> "few"
    else -> "many"
  }
  else -> if (n == 1) "one" else "other"
}

val LocalWords = staticCompositionLocalOf { Words("en") }

/** The words of the composition. */
val w: Words @Composable get() = LocalWords.current

/** Gives what is inside the words of [language], read from the app's files. */
@Composable
fun WithWords(language: String, content: @Composable () -> Unit) {
  var words by remember { mutableStateOf(Words("en")) }
  LaunchedEffect(language) {
    words = if (language == "en") Words("en") else runCatching {
      Words(language, Json.parseToJsonElement(Res.readBytes("files/words/$language.json").decodeToString()).jsonObject)
    }.getOrElse { Words("en") }
  }
  CompositionLocalProvider(LocalWords provides words, content = content)
}
