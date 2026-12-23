// What another system knows. It says so in English, for which the words are here.
package com.eschouten.aidetector.texts

import com.eschouten.aidetector.api.Fact
import com.eschouten.aidetector.api.Place
import kotlinx.datetime.LocalDate
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.intOrNull

fun name(fact: Fact): String = when (fact.name) {
  "Name" -> t("Name")
  "Group" -> t("Group")
  "Lactation number" -> t("Lactation number")
  "Last calving" -> t("Last calving")
  "Since calving" -> t("Since calving")
  "Fertility" -> t("Fertility")
  "Since last heat" -> t("Since last heat")
  "Since last insemination" -> t("Since last insemination")
  "Inseminations this lactation" -> t("Inseminations this lactation")
  "Expected to calve" -> t("Expected to calve")
  "Dry off" -> t("Dry off")
  "Born" -> t("Born")
  "Life number" -> t("Life number")
  else -> fact.name
}

fun value(fact: Fact): String {
  val value = fact.value
  return when (fact.type) {
    Fact.Type.Number -> value.doubleOrNull?.let { number(it, if (it % 1 == 0.0) 0 else 1) }
    Fact.Type.Days -> value.intOrNull?.let { counted(it, "{count} day", "{count} days") }
    Fact.Type.Date -> value.contentOrNull?.let(LocalDate.Formats.ISO::parseOrNull)?.let { capital(day(it)) }
    Fact.Type.Word -> word(value.content)
    Fact.Type.Text -> null
  } ?: value.content
}

private fun word(word: String): String = when (word) {
  "Not pregnant" -> t("Not pregnant")
  "Inseminated" -> t("Inseminated")
  "Pregnant" -> t("Pregnant")
  "Do not inseminate" -> t("Do not inseminate")
  else -> word
}

fun kind(place: Place): String? = when (place.kind) {
  "Milking robot" -> t("Milking robot")
  "Feeding station" -> t("Feeding station")
  "Gate" -> t("Gate")
  else -> place.kind
}
