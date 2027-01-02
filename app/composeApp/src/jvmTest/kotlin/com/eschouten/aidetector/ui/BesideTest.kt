package com.eschouten.aidetector.ui

import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.createFontFamilyResolver
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.sp
import com.eschouten.aidetector.api.LiveIdentity
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class BesideTest {
  private val size = Size(360f, 200f)
  private val tags = Density(1f).let { Tags(TextMeasurer(createFontFamilyResolver(), it, LayoutDirection.Ltr), TextStyle(), 14.sp, it) }

  private fun somebody(name: String, around: Rect) =
    Mark(LiveIdentity("cow", "of $name", name, emptyList()), Offset(around.center.x, around.top + 0.3f * around.height), around, tags.of(name, sure = true))

  @Test
  fun aNameLiesBesideWhomItIsOfAndCoversNobody() {
    val below = somebody("412", Rect(120f, 100f, 200f, 190f))
    val above = somebody("87", Rect(110f, 30f, 210f, 95f))
    val names = Beside().of(listOf(above, below), size, between = 1f)
    // They stay in the order in which they are drawn.
    assertEquals(listOf(above, below).map { it.identity }, names.map { it.identity })
    names.forEach { mark ->
      listOf(above, below).forEach { assertTrue(!mark.place.overlaps(it.around), "${mark.place} covers ${it.around}") }
      assertTrue(Rect(Offset.Zero, size).inflate(0.1f).let { mark.place.topLeft in it && mark.place.bottomRight in it }, "${mark.place} is in the picture")
    }
    // Who resembles nobody has no name to show.
    val nobody = above.copy(tag = null)
    assertEquals(listOf(nobody), Beside().of(listOf(nobody), size, between = 1f))
  }

  @Test
  fun aNameStaysOnItsSideUntilItCoversSomebodyThere() {
    val beside = Beside()
    fun side(vararg others: Mark): Offset = somebody("412", Rect(140f, 80f, 220f, 160f)).let { one ->
      beside.of(listOf(one, *others), size, between = 1f).first().name - one.around.center
    }
    val above = side()
    assertTrue(above.y < -40f)
    // A little of somebody is there: that is no reason yet to go elsewhere.
    assertEquals(above, side(somebody("87", Rect(140f, 0f, 220f, 60f))))
    val moved = side(somebody("87", Rect(120f, 0f, 240f, 78f)))
    assertTrue(moved.x > 40f || moved.x < -40f || moved.y > 40f)
    assertEquals(moved, side())
  }

  private fun name(x: Float, y: Float) = Rect(Offset(x - 25, y - 10), Size(50f, 20f))

  @Test
  fun namesWithRoomStayOnTheirPlaces() {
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
