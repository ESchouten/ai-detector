package com.eschouten.aidetector.texts

import com.eschouten.aidetector.api.Described
import com.eschouten.aidetector.api.Problem
import com.eschouten.aidetector.api.repository
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive

class TextsTest {
  private val sources = repository.resolve("app/composeApp/src").walk()
    .filter { it.extension == "kt" && "jvmTest" !in it.path }.map { it.readText() }.toList()

  private val literal = """"((?:[^"\\]|\\.)*)""""
  private fun found(pattern: String): Set<String> =
    sources.flatMap { Regex(pattern).findAll(it) }.map { Json.parseToJsonElement("\"${it.groupValues[1]}\"").jsonPrimitive.content }.toSet()

  /** The texts that stand in the code. Of one with a number, the form for many names it. */
  private val said = found("""\bt\(\s*$literal""")
  private val counted = found("""\bcounted\([^"]+"(?:[^"\\]|\\.)*",\s*$literal""")

  private fun translated(language: String): JsonObject =
    Json.parseToJsonElement(repository.resolve("app/composeApp/src/commonMain/composeResources/files/texts/$language.json").readText()).jsonObject

  private fun forms(text: JsonElement) = if (text is JsonArray) text.map { it.jsonPrimitive.content } else listOf(text.jsonPrimitive.content)
  private fun blanks(text: String) = Regex("""\{\w+}""").findAll(text).map { it.value }.sorted().toList()

  @Test
  fun everyTextIsInEveryLanguageWithItsBlanksAndForms() {
    assertTrue(said.size > 500 && counted.size > 10, "found ${said.size} and ${counted.size} texts")
    for (language in LANGUAGES.keys - "en") {
      val texts = translated(language)
      assertEquals(emptySet(), (said + counted) - texts.keys, "not in $language")
      assertEquals(emptySet(), texts.keys - said - counted, "only in $language")
      assertEquals(emptyList(), texts.filter { (english, text) -> forms(text).any { blanks(it) != blanks(english) } }.map { it.key }, "blanks in $language")
      val needed = (0..200).maxOf { form(language, it) } + 1
      assertEquals(emptyList(), counted.filter { (texts.getValue(it) as? JsonArray)?.size != needed }, "forms in $language")
    }
  }

  @Test
  fun everythingThatCanGoWrongHasWords() {
    val codes = Described.models.getValue("Trouble").jsonObject.getValue("properties").jsonObject.getValue("code").jsonObject
      .getValue("enum").jsonArray.map { it.jsonPrimitive.content }
    val unknown = words(Problem("code", mapOf("detail" to JsonPrimitive("?"))))
    assertEquals(emptyList(), codes.filter { words(Problem(it, mapOf("detail" to JsonPrimitive("?")))) == unknown })
  }

  @Test
  fun aNumberGoesWithTheRightFormOfAWord() {
    fun forms(language: String) = listOf(0, 1, 2, 5, 11, 12, 21, 22, 25, 101, 112).map { form(language, it) }
    assertEquals(listOf(1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1), forms("nl"))
    assertEquals(listOf(0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1), forms("fr"))
    assertEquals(listOf(2, 0, 1, 2, 2, 2, 2, 1, 2, 2, 2), forms("pl"))
    assertEquals(listOf(2, 0, 1, 2, 2, 2, 0, 1, 2, 0, 2), forms("ru"))
    assertEquals(List(11) { 0 }, forms("zh"))
    val dutch = Texts("nl", mapOf("{count} cameras" to JsonArray(listOf("{count} camera", "{count} camera’s").map(::JsonPrimitive))))
    assertEquals(listOf("1 camera", "3 camera’s"), listOf(1, 3).map { dutch.counted(it, "{count} camera", "{count} cameras", emptyArray()) })
    // What a language lacks is said in English.
    assertEquals("1 day", dutch.counted(1, "{count} day", "{count} days", emptyArray()))
  }

  @Test
  fun aSentenceThatBeginsWithAKindBeginsWithACapital() {
    val texts = translated("nl")
    val english = said.first { it.startsWith("{many}") }
    assertTrue(Texts("nl", texts).text(english, arrayOf("many" to "koeien")).startsWith("Koeien "))
    assertEquals("Eine Kuh suchen", Texts("de", translated("de")).text("Find {a}", arrayOf("a" to "eine Kuh")))
    assertEquals("İnek 412", Texts("tr", emptyMap()).capital("inek 412"))
  }

  @Test
  fun theFirstLanguageOfADeviceThatTheAppHasIsSpoken() {
    assertEquals("nl", spoken(listOf("fy-NL", "nl-NL", "en")))
    assertEquals("zh", spoken(listOf("zh_Hans_CN")))
    assertEquals("en", spoken(listOf("ja")))
  }
}
