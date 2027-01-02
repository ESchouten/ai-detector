package com.eschouten.aidetector.screens

import com.eschouten.aidetector.api.Point
import kotlin.test.Test
import kotlin.test.assertEquals

class PlacesTest {
  @Test
  fun aNewCornerComesOnTheSideThatItIsNearestTo() {
    val square = listOf(Point(0.2, 0.2), Point(0.8, 0.2), Point(0.8, 0.8), Point(0.2, 0.8))
    assertEquals(listOf(0, 1, 2, 3), listOf(Point(0.5, 0.1), Point(0.9, 0.5), Point(0.5, 0.9), Point(0.1, 0.5)).map { sideOf(square, it) })
    // The first three follow each other.
    assertEquals(listOf(-1, 0, 1), (0..2).map { sideOf(square.take(it), Point(0.5, 0.5)) })
    // Two corners in one place are no side to divide.
    assertEquals(1, sideOf(listOf(square[0], square[0], square[2]), Point(0.6, 0.5)))
  }

  @Test
  fun theAddressOfACameraIsShownWithoutItsLogin() {
    assertEquals("rtsp://192.168.1.20:554/stream?channel=1@2", withoutLogin("rtsp://admin:p@ss:word@192.168.1.20:554/stream?channel=1@2"))
    assertEquals("192.168.1.20", withoutLogin("192.168.1.20"))
    assertEquals(
      listOf("192.168.1.20", "192.168.1.20", "aidetector.local", "[fe80::1]:554"),
      listOf("rtsp://admin:secret@192.168.1.20:554/stream", "192.168.1.20", "http://aidetector.local:8070", "rtsp://[fe80::1]:554/").map(::hostOf),
    )
  }
}
