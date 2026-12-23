package com.eschouten.aidetector.app

import com.eschouten.aidetector.api.CameraView
import com.eschouten.aidetector.api.Floor
import com.eschouten.aidetector.api.LiveBox
import com.eschouten.aidetector.api.LiveFrame
import com.eschouten.aidetector.api.LiveIdentity
import com.eschouten.aidetector.api.LiveImage
import com.eschouten.aidetector.api.MapCamera
import com.eschouten.aidetector.api.Point
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue

class WhereaboutsTest {
  private fun degrees(angle: Int) = angle * PI / 180
  private val image = LiveImage(1000, 600)

  /** Straight down from 4 metres: 400 pixels of its picture are a metre at the middle of an individual. */
  private fun above(x: Double) =
    MapCamera(CameraView(focal = 2.56, bend = 0.0, tilt = degrees(90), roll = 0.0, height = 4.0, x = x, y = 4.0, turn = degrees(-90)), emptyList())

  /** Two cameras side by side, whose pictures overlap by half. */
  private val floor = Floor("cow", "map.webp", 0.0, 10.0, 8.0, size = 1.6, level = 0.8, cameras = mapOf("left" to above(4.0), "right" to above(5.25)))

  private fun near(expected: Point, actual: Point, off: Double = 0.001) =
    assertTrue(hypot(actual.x - expected.x, actual.y - expected.y) < off, "$actual is not at $expected")

  /** Around a place in the picture. With [followed] it is somebody, who can have a name. */
  private fun box(track: Int, x: Int, y: Int, name: String? = null, followed: Boolean = true) = LiveBox(
    x - 50, y - 50, x + 50, y + 50, "cow", 0.9, track,
    if (followed) listOf(Point(x - 50.0, y - 50.0), Point(x + 50.0, y - 50.0), Point(x + 50.0, y + 50.0)) else emptyList(),
    if (followed) LiveIdentity("cow", "$track", name, emptyList()) else null,
  )

  private fun seen(vararg frames: Pair<String, List<LiveBox>>) = floor.everybody { camera ->
    frames.filter { it.first == camera }.map { (camera, boxes) -> LiveFrame(camera, "cows", 2.0, image, boxes) }
  }

  @Test
  fun aPlaceIsOnTheFloorWhereTheDetectorHasIt() {
    // The same camera and places as in the detector's test_views.py.
    val view = CameraView(focal = 1.2, bend = 0.8, tilt = degrees(30), roll = degrees(10), height = 3.0, x = 2.0, y = 5.0, turn = degrees(40))
    fun at(x: Double, y: Double) = view.floor(Point(500 + 500 * x, 300 + 500 * y), image, 0.8)!!.first
    near(Point(4.919, 7.449), at(0.0, 0.0))
    near(Point(2.919, 7.894), at(0.5, 0.3))
    near(Point(6.429, 5.579), at(-0.6, -0.1))
    assertNull(view.copy(roll = 0.0).floor(Point(500.0, -500.0), image, 0.8), "above the horizon there is no floor")
  }

  @Test
  fun somebodyWithANameIsThereOnceBetweenWhereTheCamerasShowIt() {
    val (one) = seen("left" to listOf(box(1, 750, 300, "412")), "right" to listOf(box(8, 270, 300, "412"))).also { assertEquals(1, it.size) }
    assertEquals("412" to "412", one.key to one.name)
    near(Point(4.65, 4.0), one.at, 0.02)
  }

  @Test
  fun somebodyWithoutANameIsLeftOutWhereAnotherCameraShowsOne() {
    val shown = seen(
      "left" to listOf(box(1, 750, 300, "412"), box(2, 700, 300), box(3, 100, 300)),
      "right" to listOf(box(8, 250, 300), box(9, 900, 300)),
    )
    // The right camera shows 412 as number 8. Number 2 stands beside it on the same camera.
    assertEquals(setOf("412", "left#cows#2", "left#cows#3", "right#cows#9"), shown.map { it.key }.toSet())
  }

  @Test
  fun whatIsOnlyFoundAndNotFollowedIsNotOnTheFloor() {
    assertEquals(emptyList(), seen("left" to listOf(box(1, 500, 300, followed = false))))
  }

  @Test
  fun somebodyFacesWhereItWentAndTurnsTheShortWayRound() {
    val facings = Facings()
    fun faces(x: Double, y: Double, name: String = "412") = facings.of(Whereabouts(name, Point(x, y), box(1, 0, 0)), size = 1.6).facing
    assertNull(faces(5.0, 5.0))
    assertNull(faces(5.2, 5.0), "a small step says nothing yet")
    // To the left and a little up, and then to the left and a little down.
    val first = faces(4.0, 4.9)!!
    assertTrue(first < -3)
    assertEquals(first, faces(4.1, 4.9))
    assertTrue(abs(faces(3.0, 5.0)!! - first) < 0.3)
    assertNull(faces(3.0, 5.0, "233"))
  }
}
