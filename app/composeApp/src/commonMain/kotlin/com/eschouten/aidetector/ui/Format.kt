package com.eschouten.aidetector.ui

import androidx.compose.runtime.Composable
import kotlinx.datetime.LocalDateTime
import kotlinx.datetime.TimeZone
import kotlinx.datetime.toInstant
import kotlinx.datetime.toLocalDateTime
import kotlin.time.Clock
import kotlin.time.Instant

/** A moment as the server writes it: with its offset, or without it in the local time of the
 *  computer, which is mostly this device's too. */
fun instantOf(text: String): Instant? =
  runCatching { Instant.parse(text) }.getOrNull()
    ?: runCatching { LocalDateTime.parse(text.take(26)).toInstant(TimeZone.currentSystemDefault()) }.getOrNull()

/** A moment on this device's clock. */
fun localTime(text: String): LocalDateTime? = instantOf(text)?.toLocalDateTime(TimeZone.currentSystemDefault())

/** Today's moments by their time, others with their day: "10:04", "22 Sep 10:04". */
@Composable
fun moment(text: String): String {
  val at = localTime(text) ?: return text
  val today = Clock.System.now().toLocalDateTime(TimeZone.currentSystemDefault()).date
  val time = "${at.hour.toString().padStart(2, '0')}:${at.minute.toString().padStart(2, '0')}"
  return when (at.date) {
    today -> time
    else -> "${at.day} ${month(at.month.ordinal + 1)}${if (at.year != today.year) " ${at.year}" else ""} $time"
  }
}

@Composable
fun month(number: Int): String = when (number) {
  1 -> w("month.1", "Jan"); 2 -> w("month.2", "Feb"); 3 -> w("month.3", "Mar"); 4 -> w("month.4", "Apr")
  5 -> w("month.5", "May"); 6 -> w("month.6", "Jun"); 7 -> w("month.7", "Jul"); 8 -> w("month.8", "Aug")
  9 -> w("month.9", "Sep"); 10 -> w("month.10", "Oct"); 11 -> w("month.11", "Nov"); else -> w("month.12", "Dec")
}

/** A preset by its words where the app has them; a mode after its preset: "Calving Catcher, low power". */
@Composable
fun presetName(id: String): String {
  val (preset, mode) = id.split('.', limit = 2).let { it[0] to it.getOrNull(1) }
  val name = when (preset) {
    "cow-catcher" -> w("preset.cow-catcher", "Cow Catcher")
    "calving-catcher" -> w("preset.calving-catcher", "Calving Catcher")
    "calving-catcher-tailup" -> w("preset.calving-catcher-tailup", "Calving Catcher, tail up")
    "general" -> w("preset.general", "General")
    "cow" -> w("preset.cow", "Recognise cows")
    else -> preset.split('-', '_').joinToString(" ") { word -> word.replaceFirstChar { it.uppercase() } }
  }
  return if (mode == null) name else "$name, ${modeName(mode)}"
}

@Composable
fun modeName(mode: String): String = when (mode) {
  "low-power" -> w("mode.low-power", "low power")
  "high-power" -> w("mode.high-power", "high power")
  else -> mode.replace('-', ' ')
}

/** What a preset is for, in a sentence, for choosing it. */
@Composable
fun presetPurpose(id: String): String? = when (id.substringBefore('.')) {
  "cow-catcher" -> w("purpose.cow-catcher", "Sees cows mounting each other: a cow in heat.")
  "calving-catcher" -> w("purpose.calving-catcher", "Sees a cow calving.")
  "calving-catcher-tailup" -> w("purpose.calving-catcher-tailup", "Sees a cow lifting her tail before calving.")
  "general" -> w("purpose.general", "Records people, animals and vehicles.")
  "cow" -> w("purpose.cow", "Knows each cow by her coat, and says who it is in alerts and recordings.")
  else -> null
}

/** A kind of individual, as one is called: "Cow". */
@Composable
fun kindName(kind: String): String = when (kind) {
  "cow" -> w("kind.cow", "Cow")
  else -> kind.replaceFirstChar { it.uppercase() }
}

/** A kind's name inside a sentence: lower case, but for languages that write nouns with a capital. */
@Composable
fun kindWord(kind: String): String = kindName(kind).let { if (w.language == "de") it else it.lowercase() }

@Composable
fun kindPlural(kind: String): String = when (kind) {
  "cow" -> w("kind.cows", "Cows")
  else -> kind.replaceFirstChar { it.uppercase() }
}

/** Bytes as a person reads them: 3.4 GB. */
fun bytes(count: Long): String {
  val units = listOf("B", "KB", "MB", "GB", "TB")
  var value = count.toDouble()
  var unit = 0
  while (value >= 1000 && unit < units.lastIndex) { value /= 1000; unit++ }
  val shown = if (value >= 100 || unit == 0) value.toInt().toString() else ((value * 10).toInt() / 10.0).toString()
  return "$shown ${units[unit]}"
}
