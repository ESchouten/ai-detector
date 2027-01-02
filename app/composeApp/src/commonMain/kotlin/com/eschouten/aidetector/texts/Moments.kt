// Dates, times and sizes, as people write them in the language on the screen.
package com.eschouten.aidetector.texts

import kotlin.math.pow
import kotlin.math.roundToLong
import kotlin.time.Clock
import kotlin.time.Duration
import kotlin.time.Duration.Companion.days
import kotlin.time.Duration.Companion.hours
import kotlin.time.Duration.Companion.minutes
import kotlin.time.Instant
import kotlinx.datetime.DatePeriod
import kotlinx.datetime.LocalDate
import kotlinx.datetime.LocalDateTime
import kotlinx.datetime.LocalTime
import kotlinx.datetime.TimeZone
import kotlinx.datetime.TimeZoneContext
import kotlinx.datetime.minus
import kotlinx.datetime.number
import kotlinx.datetime.toInstant
import kotlinx.datetime.toLocalDateTime
import kotlinx.datetime.todayIn

private val zone: TimeZone get() = TimeZoneContext.System.currentTimeZone()

fun Instant.here(): LocalDateTime = toLocalDateTime(zone)

fun LocalDateTime.instant(): Instant = toInstant(zone)

fun today(): LocalDate = Clock.System.todayIn(zone)

private fun two(number: Int) = number.toString().padStart(2, '0')

/** 14:05 */
fun clock(time: LocalTime): String = "${two(time.hour)}:${two(time.minute)}"

/** today, yesterday, Wed 23 Dec, or 23 Dec 2025: as it is within a sentence. */
fun day(date: LocalDate): String {
  val today = today()
  return when {
    date == today -> t("today")
    date == today.minus(DatePeriod(days = 1)) -> t("yesterday")
    date.year == today.year -> t(
      "{weekday} {day} {month}",
      "weekday" to weekday(date),
      "day" to date.day,
      "month" to month(date),
    )
    else -> t("{day} {month} {year}", "day" to date.day, "month" to month(date), "year" to date.year)
  }
}

fun weekday(date: LocalDate): String = t("Mon Tue Wed Thu Fri Sat Sun").split(' ')[date.dayOfWeek.ordinal]

private fun month(date: LocalDate) =
  t("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec").split(' ')[date.month.number - 1]

/** Wednesday 23 December */
fun wholeDay(date: LocalDate): String = capital(
  t(
    "{weekday} {day} {month}",
    "weekday" to t("Monday Tuesday Wednesday Thursday Friday Saturday Sunday").split(' ')[date.dayOfWeek.ordinal],
    "day" to date.day,
    "month" to t("January February March April May June July August September October November December").split(' ')[date.month.number - 1],
  ),
)

/** today 14:05 */
fun moment(at: LocalDateTime): String = "${day(at.date)} ${clock(at.time)}"

fun moment(at: Instant): String = moment(at.here())

/** 13:40, or on another day Wed 13:40: where there is little room. */
fun brief(at: LocalDateTime): String = if (at.date == today()) clock(at.time) else capital("${weekday(at.date)} ${clock(at.time)}")

/** How long ago something was, or when, once that says more. */
fun ago(at: Instant, now: Instant = Clock.System.now()): String {
  val gone = now - at
  return when {
    gone < 1.minutes -> t("just now")
    gone < 12.hours -> t("{time} ago", "time" to duration(gone))
    else -> moment(at)
  }
}

/** In its largest two units at most: 45 s, 12 min, 3 h 20 min, 2 days. */
fun duration(time: Duration): String = when {
  time < 1.minutes -> t("{count} s", "count" to time.inWholeSeconds)
  time < 1.hours -> t("{count} min", "count" to time.inWholeMinutes)
  time < 1.days -> {
    val minutes = (time - time.inWholeHours.hours).inWholeMinutes
    val hours = t("{count} h", "count" to time.inWholeHours)
    if (minutes == 0L) hours else "$hours ${t("{count} min", "count" to minutes)}"
  }
  else -> counted(time.inWholeDays.toInt(), "{count} day", "{count} days")
}

/** With a comma where the language has one: 1,5. */
fun number(value: Double, decimals: Int = 0): String {
  val scale = 10.0.pow(decimals)
  val rounded = (value * scale).roundToLong()
  val whole = (rounded / scale.toLong()).toString()
  if (decimals == 0) return whole
  val rest = (rounded % scale.toLong()).toString().padStart(decimals, '0')
  return whole + (if (texts.language in setOf("en", "zh")) '.' else ',') + rest
}

fun percent(share: Double): String = "${(share * 100).roundToLong()}%"

/** As the makers of disks count: 12 GB is 12 thousand million bytes. */
fun bytes(size: Long): String {
  val units = listOf("kB", "MB", "GB", "TB")
  val unit = units.indices.last { it == 0 || size >= 1000.0.pow(it + 1) }
  val value = size / 1000.0.pow(unit + 1)
  return "${number(value, if (value < 10 && unit > 0) 1 else 0)} ${units[unit]}"
}
