package com.eschouten.aidetector.texts

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.time.Clock
import kotlin.time.Duration.Companion.days
import kotlin.time.Duration.Companion.hours
import kotlin.time.Duration.Companion.minutes
import kotlin.time.Duration.Companion.seconds
import kotlinx.datetime.DatePeriod
import kotlinx.datetime.LocalDate
import kotlinx.datetime.LocalDateTime
import kotlinx.datetime.LocalTime
import kotlinx.datetime.minus

class MomentsTest {
  @Test
  fun aDayIsCalledByHowLongAgoItIs() {
    assertEquals("today", day(today()))
    assertEquals("yesterday 09:05", moment(LocalDateTime(today().minus(DatePeriod(days = 1)), LocalTime(9, 5))))
    assertEquals("23 Dec 2019", day(LocalDate(2019, 12, 23)))
  }

  @Test
  fun howLongSomethingTakesIsSaidInItsLargestUnits() {
    assertEquals(
      listOf("45 s", "12 min", "3 h", "3 h 20 min", "1 day", "2 days"),
      listOf(45.seconds, 12.minutes + 30.seconds, 3.hours, 3.hours + 20.minutes, 25.hours, 2.days).map(::duration),
    )
    val now = Clock.System.now()
    assertEquals(listOf("just now", "5 min ago"), listOf(20.seconds, 5.minutes).map { ago(now - it, now) })
    assertEquals(moment(now - 13.hours), ago(now - 13.hours, now))
  }

  @Test
  fun aSizeIsRoundedToWhatMatters() {
    assertEquals(listOf("0 kB", "820 kB", "1.5 MB", "12 GB", "2.0 TB"), listOf(0L, 820_000L, 1_540_000L, 12_300_000_000L, 1_999_000_000_000L).map(::bytes))
    assertEquals("87%", percent(0.871))
  }
}
