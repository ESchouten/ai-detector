package com.eschouten.aidetector

import androidx.compose.runtime.mutableStateListOf
import com.eschouten.aidetector.api.Filter
import com.eschouten.aidetector.api.Stage
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlinx.datetime.LocalDate

class RoutesTest {
  @Test
  fun everyPageIsFoundAgainAtItsAddress() {
    val day = LocalDate(2026, 12, 23)
    val filter = Filter("cows", Stage.Wrong, "barn", "cow", "412 & 7/8", day, day)
    val routes = listOf(Route.Today, Route.Search, Route.Days, Route.Recordings(), Route.Recordings(filter), Route.Settings, Route.One("cow", "Klara 7/8 #1?")) +
      listOf(null, View.Camera("barn"), View.Plan, View.Moment("cows/approved/2026-12-23T14-05-00")).map(Route::Site) +
      SettingsPage.entries.map(Route::Setting) + SetupStep.entries.map(Route::Setup) +
      Editable.entries.flatMap { listOf(Route.Edit(it), Route.Edit(it, "barn")) }
    routes.forEach { assertEquals(it, routeAt(it.address())) }
    assertEquals("recordings?category=cows&stage=rejected", Route.Recordings(Filter("cows", Stage.Wrong)).address())
  }

  @Test
  fun anAddressOfNothingOpensNothing() {
    listOf("", "elsewhere", "settings/elsewhere", "edit", "setup/", "camera", "one/cow", "recordings?since=soon").forEach { assertNull(routeAt(it), it) }
    assertEquals(Route.Recordings(Filter(camera = "barn")), routeAt("recordings?stage=maybe&camera=barn"), "a stage of a later version is left out")
  }

  @Test
  fun aTypedAddressHasThePagesUnderItThatOneComesBy() {
    assertEquals(listOf(Route.Settings, Route.Setting(SettingsPage.Cameras), Route.Edit(Editable.Camera, "barn")), wayTo(Route.Edit(Editable.Camera, "barn")))
    assertEquals(listOf(Route.Search, Route.One("cow", "412")), wayTo(Route.One("cow", "412")))
    assertEquals(listOf(Route.Recordings(), seen("cows/approved/1")), wayTo(seen("cows/approved/1")))
    assertEquals(listOf(Route.Site(), barn), wayTo(barn))
    assertEquals(listOf<Route>(Route.Today), wayTo(Route.Today))
  }

  private fun pages(vararg open: Route) = Pages(mutableStateListOf(*open))
  private fun seen(recording: String) = Route.Site(View.Moment(recording))
  private val barn = Route.Site(View.Camera("barn"))

  @Test
  fun eachPartIsThereOnceSoThatBackLeadsOutOfIt() {
    val pages = pages(Route.Today)
    pages.go(Route.One("cow", "412"))
    pages.go(seen("cows/approved/1"))
    pages.go(seen("cows/approved/2"))
    pages.go(Route.One("cow", "87"))
    assertEquals(listOf(Route.Today, seen("cows/approved/2"), Route.One("cow", "87")), pages.open.toList())
    repeat(3) { pages.back() }
    assertEquals(listOf<Route>(Route.Today), pages.open.toList())
  }

  @Test
  fun fromOneCameraOrOneOfThemToTheNextLeadsBackToAllOfThem() {
    val pages = pages(Route.Site(), barn)
    pages.go(Route.Site(View.Camera("yard")))
    assertEquals(listOf(Route.Site(), Route.Site(View.Camera("yard"))), pages.open.toList())
    pages.go(Route.Site())
    assertEquals(listOf<Route>(Route.Site()), pages.open.toList())
    pages.start(Route.Search)
    pages.go(Route.One("cow", "412"))
    pages.go(Route.One("cow", "87"))
    assertEquals(listOf(Route.Search, Route.One("cow", "87")), pages.open.toList())
  }

  @Test
  fun whatIsChosenAmongRecordingsLeadsBackToThem() {
    val pages = pages(Route.Site(), barn, Route.Recordings())
    pages.go(seen("cows/approved/1"))
    pages.back()
    assertEquals(Route.Recordings(), pages.current)
    pages.back()
    assertEquals(barn, pages.current)
  }

  @Test
  fun whereOneBeginsNothingLiesUnderItAndBackLeadsToToday() {
    val pages = pages(Route.Settings, Route.Setting(SettingsPage.Cameras))
    pages.start(Route.Site())
    assertEquals(listOf<Route>(Route.Site()), pages.open.toList())
    repeat(2) {
      pages.back()
      assertEquals(listOf<Route>(Route.Today), pages.open.toList())
    }
  }

  @Test
  fun aListStandsBesideWhatIsChosenInItWhereThereIsRoom() {
    val (cow, moment) = Route.One("cow", "412") to seen("cows/approved/1")
    val (cameras, edit) = Route.Setting(SettingsPage.Cameras) to Route.Edit(Editable.Camera, "barn")
    fun shown(vararg open: Route, wide: Boolean = false, names: Boolean = true) = beside(open.toList(), wide, names)
    assertEquals(listOf(Route.Today, Route.Site()), shown(Route.Today))
    assertEquals(listOf(Route.Today, cow), shown(Route.Today, barn, cow))
    assertEquals(listOf(Route.Today, barn, cow), shown(Route.Today, barn, cow, wide = true))
    assertEquals(listOf(Route.Today, Route.Site(), Route.Search), shown(Route.Today, wide = true), "somebody shows there until one is chosen")
    assertEquals(listOf(Route.Today, Route.Site()), shown(Route.Today, wide = true, names = false))
    assertEquals(listOf(Route.Search, cow), shown(Route.Search, cow))
    assertEquals(listOf(Route.Settings, cameras), shown(Route.Settings))
    assertEquals(listOf(Route.Settings, edit), shown(Route.Settings, cameras, edit))
    // A picture has all the room that there is.
    assertEquals(listOf<Route>(barn), shown(Route.Site(), barn))
    assertEquals(listOf<Route>(moment), shown(Route.Recordings(), moment, wide = true))
  }

  @Test
  fun theWayThatOneBeganStaysMarked() {
    assertEquals(Route.Today, begun(listOf(Route.Today, barn)))
    assertEquals(Route.Site(), begun(listOf(barn, Route.One("cow", "412"))))
    assertEquals(Route.Recordings(), begun(listOf(Route.Recordings(Filter(stage = Stage.Wrong)), seen("cows/rejected/1"))))
    assertEquals(Route.Settings, begun(listOf(Route.Today, Route.Edit(Editable.Camera))))
  }

  @Test
  fun leavingWhatIsNotSavedWaitsForAnAnswer() {
    val pages = pages(Route.Today, Route.Settings, Route.Edit(Editable.Camera))
    pages.unsaved = true
    pages.back()
    assertNotNull(pages.leaving)
    pages.answer(leave = false)
    assertEquals(Route.Edit(Editable.Camera), pages.current)
    pages.start(Route.Today)
    pages.answer(leave = true)
    assertEquals(listOf<Route>(Route.Today), pages.open.toList())
    assertNull(pages.leaving)
  }

  @Test
  fun whatIsSavedIsLeftWithoutAQuestion() {
    val pages = pages(Route.Today, Route.Edit(Editable.Camera))
    pages.unsaved = true
    pages.done()
    assertEquals(Route.Today, pages.current)
    assertNull(pages.leaving)
  }
}
