package com.eschouten.aidetector

import androidx.compose.runtime.mutableStateListOf
import com.eschouten.aidetector.api.Filter
import com.eschouten.aidetector.api.Stage
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlinx.datetime.LocalDate

class RoutesTest {
  @Test
  fun everyPageIsFoundAgainAtItsAddress() {
    val day = LocalDate(2026, 12, 23)
    val filter = Filter("cows", Stage.Wrong, "barn", "cow", "412 & 7/8", day, day)
    val routes = listOf(Route.Live, Route.Days, Route.OneCamera("barn"), Route.Recordings(), Route.Recordings(filter), Route.Settings) +
      listOf(Route.OneRecording("cows/approved/2026-12-23T14-05-00"), Route.Individuals("cow"), Route.OneIndividual("cow", "Klara 7/8 #1?")) +
      SettingsPage.entries.map(Route::Setting) + SetupStep.entries.map(Route::Setup) +
      Editable.entries.flatMap { listOf(Route.Edit(it), Route.Edit(it, "barn")) }
    routes.forEach { assertEquals(it, routeAt(it.address())) }
    assertEquals("recordings?category=cows&stage=rejected", Route.Recordings(Filter("cows", Stage.Wrong)).address())
  }

  @Test
  fun anAddressOfNothingOpensNothing() {
    listOf("", "elsewhere", "settings/elsewhere", "edit", "setup/", "camera", "recordings?since=soon").forEach { assertNull(routeAt(it), it) }
    assertEquals(Route.Recordings(Filter(camera = "barn")), routeAt("recordings?stage=maybe&camera=barn"), "a stage of a later version is left out")
  }

  @Test
  fun aTypedAddressHasThePagesUnderItThatOneComesBy() {
    assertEquals(listOf(Route.Live, Route.Settings, Route.Setting(SettingsPage.Cameras), Route.Edit(Editable.Camera, "barn")), wayTo(Route.Edit(Editable.Camera, "barn")))
    assertEquals(listOf(Route.Live, Route.Individuals("cow"), Route.OneIndividual("cow", "412")), wayTo(Route.OneIndividual("cow", "412")))
    assertEquals(listOf<Route>(Route.Live), wayTo(Route.Live))
  }

  private fun pages(vararg open: Route) = Pages(mutableStateListOf(*open))

  @Test
  fun whatIsChosenFromAListTakesThePlaceOfWhatWasChosenBefore() {
    val pages = pages(Route.Live)
    pages.start(Route.Recordings())
    pages.go(Route.OneRecording("cows/approved/1"))
    pages.go(Route.OneRecording("cows/approved/2"))
    assertEquals(listOf(Route.Live, Route.Recordings(), Route.OneRecording("cows/approved/2")), pages.open.toList())
    assertTrue(pages.hasList(pages.current))
    pages.back()
    pages.back()
    pages.back()
    assertEquals(listOf<Route>(Route.Live), pages.open.toList())
  }

  @Test
  fun aRecordingThatIsOpenedFromACameraHasNoListBesideIt() {
    val pages = pages(Route.Live, Route.OneCamera("barn"), Route.OneRecording("cows/approved/1"))
    assertFalse(pages.hasList(pages.current))
    assertEquals(Route.OneCamera("barn"), pages.under(pages.current))
  }

  @Test
  fun mainPagesStandOverTheFirstOneAndNotOverEachOther() {
    val pages = pages(Route.Live)
    pages.start(Route.Settings)
    pages.go(Route.Setting(SettingsPage.Cameras))
    pages.start(Route.Individuals("cow"))
    assertEquals(listOf(Route.Live, Route.Individuals("cow")), pages.open.toList())
    pages.start(Route.Live)
    assertEquals(listOf<Route>(Route.Live), pages.open.toList())
  }

  @Test
  fun leavingWhatIsNotSavedWaitsForAnAnswer() {
    val pages = pages(Route.Live, Route.Settings, Route.Edit(Editable.Camera))
    pages.unsaved = true
    pages.back()
    assertNotNull(pages.leaving)
    pages.answer(leave = false)
    assertEquals(Route.Edit(Editable.Camera), pages.current)
    pages.start(Route.Live)
    pages.answer(leave = true)
    assertEquals(listOf<Route>(Route.Live), pages.open.toList())
    assertNull(pages.leaving)
  }

  @Test
  fun whatIsSavedIsLeftWithoutAQuestion() {
    val pages = pages(Route.Live, Route.Edit(Editable.Camera))
    pages.unsaved = true
    pages.done()
    assertEquals(Route.Live, pages.current)
    assertNull(pages.leaving)
  }
}
