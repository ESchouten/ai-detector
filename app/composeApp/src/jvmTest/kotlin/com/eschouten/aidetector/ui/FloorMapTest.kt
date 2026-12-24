package com.eschouten.aidetector.ui

import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class FloorMapTest {
  private val size = Size(360f, 200f)
  private fun name(x: Float, y: Float) = Rect(Offset(x - 25, y - 10), Size(50f, 20f))

  @Test
  fun aNameWithRoomStaysOnItsPlace() {
    val names = listOf(name(100f, 100f), name(100f, 130f), name(160f, 100f))
    assertEquals(names, apart(names, size))
  }

  @Test
  fun namesInACrowdMakeWayForEachOtherAndStayOnTheMap() {
    // In a corner, along a side that is too short for all of them, and in the middle.
    val crowds = listOf(
      List(12) { name(10f + it % 4 * 12, 5f + it / 4 * 9) }, List(14) { name(350f, 100f + it) }, List(20) { name(180f + it % 5 * 15, 90f + it / 5 * 6) },
    )
    crowds.map { apart(it, size) }.forEach { names ->
      names.forEachIndexed { index, one ->
        assertTrue(one.left >= 0 && one.top >= 0 && one.right <= size.width && one.bottom <= size.height, "$one is on the map")
        names.drop(index + 1).forEach { assertTrue(!it.deflate(0.1f).overlaps(one), "$one covers $it") }
      }
    }
  }
}
