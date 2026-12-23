package com.eschouten.aidetector.ui

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * Every language has every text the app shows, with the same blanks as the English, and a text
 * that counts has each plural form its language needs.
 */
class WordsTest {
  private val folder = File(System.getProperty("words"))

  /** The English texts, read from the calls in the sources: a key and a text, or a key and two. */
  private val english: Map<String, List<String>> = run {
    val sources = folder.resolve("../../../..").walk().filter { it.extension == "kt" && "Test/" !in it.invariantSeparatorsPath }.joinToString("\n") { it.readText() }
    val text = """"((?:[^"\\]|\\.)*)""""
    val single = Regex("""\b(?:w|words)\(\s*"([A-Za-z0-9_.\-]+)"\s*,\s*$text""").findAll(sources).map { it.groupValues[1] to listOf(it.groupValues[2]) }
    val counted = Regex("""\bw\.count\(\s*"([A-Za-z0-9_.\-]+)"\s*,[^,]+,\s*$text\s*,\s*$text""").findAll(sources)
      .map { it.groupValues[1] to listOf(it.groupValues[2], it.groupValues[3]) }
    (single + counted).toMap()
  }

  @Test
  fun theTextsAreFoundInTheSources() {
    assertTrue(english.size > 400, "found only ${english.size} texts")
  }

  @Test
  fun everyLanguageHasEveryText() {
    val problems = (LANGUAGES - "en").flatMap { language ->
      val file = folder.resolve("$language.json")
      if (!file.exists()) return@flatMap listOf("$language has no file")
      val texts = Json.parseToJsonElement(file.readText()).jsonObject
      val forms = (0..200).map { plural(language, it) }.toSet()
      (texts.keys - english.keys).map { "$language has $it, which the app does not use" } +
        english.flatMap { (key, englishTexts) ->
          val translation = texts[key] ?: return@flatMap listOf("$language lacks $key")
          val blanks = blanks(englishTexts.last()) - "{n}"
          when {
            englishTexts.size == 1 && translation !is JsonPrimitive -> listOf("$language.$key should be one text")
            englishTexts.size == 1 -> listOfNotNull(
              "$language.$key has ${blanks(translation.jsonPrimitive.content)}, English ${blanks(englishTexts[0])}"
                .takeIf { blanks(translation.jsonPrimitive.content) != blanks(englishTexts[0]) })
            translation !is JsonObject -> listOf("$language.$key should have plural forms")
            else -> (forms - translation.keys).map { "$language.$key lacks the form $it" } +
              translation.values.mapNotNull { form ->
                val own = blanks(form.jsonPrimitive.content) - "{n}"
                "$language.$key has $own, English $blanks".takeIf { own != blanks }
              }
          }
        }
    }
    assertEquals(emptyList(), problems)
  }

  private fun blanks(text: String) = Regex("""\{\w+\}""").findAll(text).map { it.value }.toSet()
}
