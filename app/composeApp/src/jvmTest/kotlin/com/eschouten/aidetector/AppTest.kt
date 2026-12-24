package com.eschouten.aidetector

import androidx.compose.runtime.Composable
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.test.ComposeUiTest
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.SemanticsMatcher
import androidx.compose.ui.test.SemanticsNodeInteraction
import androidx.compose.ui.test.hasAnyAncestor
import androidx.compose.ui.test.hasClickAction
import androidx.compose.ui.test.hasContentDescription
import androidx.compose.ui.test.hasScrollAction
import androidx.compose.ui.test.hasSetTextAction
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.isToggleable
import androidx.compose.ui.test.onFirst
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextReplacement
import androidx.compose.ui.test.v2.runSkikoComposeUiTest
import com.eschouten.aidetector.api.AgrigateAt
import com.eschouten.aidetector.api.AgrigateState
import com.eschouten.aidetector.api.Camera
import com.eschouten.aidetector.api.CameraChange
import com.eschouten.aidetector.api.CameraLogin
import com.eschouten.aidetector.api.CameraStream
import com.eschouten.aidetector.api.CameraView
import com.eschouten.aidetector.api.Candidate
import com.eschouten.aidetector.api.Category
import com.eschouten.aidetector.api.Changed
import com.eschouten.aidetector.api.Check
import com.eschouten.aidetector.api.Detector
import com.eschouten.aidetector.api.DetectorPreset
import com.eschouten.aidetector.api.Filter
import com.eschouten.aidetector.api.Floor
import com.eschouten.aidetector.api.FoundAgrigate
import com.eschouten.aidetector.api.FoundCamera
import com.eschouten.aidetector.api.FoundCameras
import com.eschouten.aidetector.api.Kind
import com.eschouten.aidetector.api.Last
import com.eschouten.aidetector.api.LiveBox
import com.eschouten.aidetector.api.LiveFrame
import com.eschouten.aidetector.api.LiveIdentity
import com.eschouten.aidetector.api.LiveImage
import com.eschouten.aidetector.api.MapCamera
import com.eschouten.aidetector.api.Named
import com.eschouten.aidetector.api.Naming
import com.eschouten.aidetector.api.NewRecipient
import com.eschouten.aidetector.api.Page
import com.eschouten.aidetector.api.Paired
import com.eschouten.aidetector.api.PairedChat
import com.eschouten.aidetector.api.PairingLink
import com.eschouten.aidetector.api.PairingRequest
import com.eschouten.aidetector.api.PairingState
import com.eschouten.aidetector.api.Place
import com.eschouten.aidetector.api.PresetChoice
import com.eschouten.aidetector.api.Problem
import com.eschouten.aidetector.api.Recipient
import com.eschouten.aidetector.api.RecipientChange
import com.eschouten.aidetector.api.Recognition
import com.eschouten.aidetector.api.Recording
import com.eschouten.aidetector.api.Recovery
import com.eschouten.aidetector.api.Review
import com.eschouten.aidetector.api.Server
import com.eschouten.aidetector.api.SightingDetail
import com.eschouten.aidetector.api.Someone
import com.eschouten.aidetector.api.Stage
import com.eschouten.aidetector.api.Status
import com.eschouten.aidetector.api.StatusTold
import com.eschouten.aidetector.api.Task
import com.eschouten.aidetector.api.TaskChoice
import com.eschouten.aidetector.api.Trouble
import com.eschouten.aidetector.api.Watched
import com.eschouten.aidetector.api.json
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlin.time.Clock
import kotlin.time.Duration.Companion.days
import kotlin.time.Instant
import kotlinx.datetime.LocalDateTime
import kotlinx.serialization.json.JsonObject

/** What a person does with the app, from the screen to the server and back. */
@OptIn(ExperimentalTestApi::class)
class AppTest {
  private val server = MadeUp()
  private val device = Device()

  @AfterTest
  fun close() = server.close()

  private val barn = Camera("barn", "Barn", "rtsp://admin:secret@192.168.1.20/stream", null, listOf("heat"))
  private val heat = Detector(
    "heat", "Heat", "cow", PresetChoice("cow-catcher"), brought = false, mapOf("barn" to Watched()), emptyList(), alarm = false, connection = null, asks = false,
  )

  private val cow = Kind("cow", "cow", "a cow", "cows", Recognition(PresetChoice("cow"), recognises = true, listOf("barn"), null), kept = true, agrigate = true)

  private fun MadeUp.watches() {
    snapshot = snapshot.copy(cameras = listOf(barn), detectors = listOf(heat))
    status = Status(Status.State.Watching, on = true)
  }

  private fun shown(wide: Boolean = true, app: @Composable () -> Unit = { App(device, Server(server.address)) }, look: suspend ComposeUiTest.() -> Unit) =
    runSkikoComposeUiTest(if (wide) Size(1280f, 900f) else Size(400f, 860f)) {
      setContent(app)
      look()
    }

  private fun ComposeUiTest.find(matcher: SemanticsMatcher): SemanticsNodeInteraction {
    waitUntil(matcher.description, 20_000) { onAllNodes(matcher).fetchSemanticsNodes().isNotEmpty() }
    return onAllNodes(matcher).onFirst()
  }

  private fun ComposeUiTest.see(text: String) = find(hasText(text, substring = true) or hasContentDescription(text))
  private fun ComposeUiTest.press(text: String) {
    val button = (hasText(text) or hasContentDescription(text)) and hasClickAction()
    val it = find(button)
    if (onAllNodes(button and hasAnyAncestor(hasScrollAction())).fetchSemanticsNodes().isNotEmpty()) it.performScrollTo()
    it.performClick()
  }

  private fun ComposeUiTest.type(field: String, text: String) = find(hasText(field) and hasSetTextAction()).performTextReplacement(text)

  /** What was sent with the only such call, once it was made. */
  private inline fun <reified T> ComposeUiTest.sent(call: String): T {
    waitUntil("$call among ${server.asked.map { it.call }}", 20_000) { server.asked.any { it.call == call } }
    return json.decodeFromString(server.asked.single { it.call == call }.body)
  }

  @Test
  fun aPhoneGetsInWithACodeAndKeepsItsKey() {
    server.watches()
    server.answer("POST pair") { Paired("the-key") }
    shown(wide = false, { PhoneApp(device) }) {
      type("Address", server.address.removePrefix("http://"))
      type("Code of six digits", "123 456")
      press("Connect")
      assertEquals(PairingRequest("123456", "Phone"), sent("POST pair"))
      see("Barn")
    }
    assertEquals(server.address to "the-key", device.kept("address") to device.kept("key"))
    assertEquals("the-key", server.asked.last { it.call == "GET snapshot" }.key)
  }

  @Test
  fun damagedSettingsArePutRightFromWithinTheApp() {
    server.watches()
    server.refuse("GET snapshot", Problem.SETTINGS_DAMAGED)
    server.answer("GET settings/recovery") { Recovery(possible = true) }
    server.answer("POST settings/recover") {
      server.answer("GET snapshot") { server.snapshot }
      Changed(null, server.snapshot)
    }
    shown {
      see("The settings cannot be read")
      press("Go back to the last settings that worked")
      see("Barn")
    }
  }

  @Test
  fun whatHappensMeanwhileShowsByItself() {
    server.watches()
    shown {
      see("Watching")
      server.change(server.snapshot.copy(cameras = listOf(barn.copy(name = "Calving pen"))))
      see("Calving pen")
      server.tell(StatusTold(Status(Status.State.Failed, on = true, Trouble("detector_not_ready"), failing = true)))
      see("Not watching")

      server.status = Status(Status.State.Watching, on = true)
      server.stop()
      see("No connection")
      server.start()
      see("Watching")
    }
  }

  @Test
  fun whoChecksRecordingsGoesFromOneToTheNext() {
    server.watches()
    var recordings = (1..3).map {
      Recording("mounts/unvalidated/$it", "mounts", Stage.Unchecked, LocalDateTime(2026, 12, 23, 14, it), 5.0, 0.8, camera = "barn", media = emptyList())
    }.reversed()
    server.answer("GET recordings/categories") { listOf(Category("mounts", listOf("heat"))) }
    server.answer("GET recordings") { Page(recordings, recordings.size, null, 0) }
    recordings.forEach { recording ->
      server.answer("GET recordings/${recording.id}") { recordings.first { it.id == recording.id } }
      server.answer("PUT recordings/${recording.id}/review") {
        recording.copy(stage = Stage.Right, review = Review(true, Review.Reviewer.App)).also { checked -> recordings = recordings.map { if (it.id == checked.id) checked else it } }
      }
    }
    val pages = Pages(mutableStateListOf(Route.Live))
    shown(app = { App(device, Server(server.address), pages) }) {
      see("Barn")
      pages.start(Route.Recordings(Filter(stage = Stage.Unchecked)))
      pages.go(Route.OneRecording("mounts/unvalidated/3"))
      // It is called as the detector that records there, and not as the folder.
      see("Heat")
      press("Correct")
      assertEquals("""{"right":true}""", sent<JsonObject>("PUT recordings/mounts/unvalidated/3/review").toString())
      waitUntil("the next one", 20_000) { pages.current == Route.OneRecording("mounts/unvalidated/2") }
    }
  }

  @Test
  fun somebodyOnTheLivePictureGetsAName() {
    server.watches()
    server.snapshot = server.snapshot.copy(kinds = listOf(cow))
    val seen = LiveIdentity("cow", "a".repeat(32), null, listOf(Candidate("412", 0.8)))
    server.answer("GET individuals/cow/sightings/${seen.sighting}") {
      SightingDetail(seen.sighting, Instant.parse("2026-12-23T13:05:00Z"), 0, null, emptyList(), emptyList())
    }
    server.answer("POST individuals/cow/name") { Named("233") }
    val pages = Pages(mutableStateListOf(Route.Live, Route.OneCamera("barn")))
    shown(app = { App(device, Server(server.address), pages) }) {
      see("Barn")
      see("Watching")
      server.tell(LiveFrame("barn", "heat", 60.0, LiveImage(1000, 600), listOf(LiveBox(100, 100, 300, 300, "cow", 0.9, 1, emptyList(), seen))))
      press("412?")
      see("Is this cow 412?")
      press("No")
      type("Name or number", " 233 ")
      press("Save")
      assertEquals(Naming(listOf(seen.sighting), "233", confirmed = false), sent("POST individuals/cow/name"))
    }
  }

  @Test
  fun whoIsLookedForShowsOnItsCameraAndElseWhereItWasLast() {
    server.watches()
    val yard = Camera("yard", "Yard", "rtsp://192.168.1.21/stream", null, listOf("heat"))
    server.snapshot = server.snapshot.copy(cameras = listOf(barn, yard), kinds = listOf(cow.copy(recognition = cow.recognition!!.copy(cameras = listOf("barn", "yard")))))
    val yesterday = Clock.System.now() - 1.days
    server.answer("GET individuals") {
      listOf("41" to "yard", "412" to "yard", "87" to null).map { (name, camera) -> Someone("cow", name, camera?.let { Last(it, yesterday) }) }
    }
    shown {
      type("Search a name or number", "41")
      see("Last seen: yesterday")
      press("Cow 412")
      see("Yard")
      val seen = LiveIdentity("cow", "a".repeat(32), "412", emptyList())
      server.tell(LiveFrame("barn", "heat", 60.0, LiveImage(1000, 600), listOf(LiveBox(100, 100, 300, 300, "cow", 0.9, 1, emptyList(), seen))))
      see("Now on camera")
      see("Barn")
      assertEquals(0, onAllNodes(hasText("Yard")).fetchSemanticsNodes().size)
      type("412", "9")
      see("Nobody has this name.")
      press("Clear")
      see("Yard")
    }
  }

  @Test
  fun theFloorPlanStaysFoldedInUntilSomebodyWantsItOnThisDevice() {
    server.watches()
    val above = MapCamera(CameraView(focal = 1.2, bend = 0.0, tilt = 1.5, roll = 0.0, height = 4.0, x = 4.0, y = 4.0, turn = 0.0), emptyList())
    val picture = "The floor that these cameras see, from above"
    shown {
      see("Barn")
      assertEquals(0, onAllNodes(hasText("Floor plan")).fetchSemanticsNodes().size)
    }
    server.answer("GET maps") { listOf(Floor("cow", "map.webp", 0.0, 8.0, 8.0, 1.6, 0.8, mapOf("barn" to above))) }
    shown {
      see("Floor plan")
      assertEquals(0, onAllNodes(hasContentDescription(picture)).fetchSemanticsNodes().size)
      press("Floor plan")
      see(picture)
      val seen = LiveIdentity("cow", "a".repeat(32), "412", emptyList())
      val guess = LiveIdentity("cow", "b".repeat(32), null, listOf(Candidate("87", 0.7)))
      server.tell(
        LiveFrame("barn", "heat", 60.0, LiveImage(1000, 600), listOf(
          LiveBox(400, 200, 600, 400, "cow", 0.9, 1, emptyList(), seen), LiveBox(100, 200, 300, 400, "cow", 0.9, 2, emptyList(), guess),
        )),
      )
      see("412, 87?")
    }
    shown { see(picture) }
  }

  @Test
  fun whatWasTypedIsNotLostByLeavingThePage() {
    server.watches()
    val pages = Pages(mutableStateListOf(Route.Live))
    shown(app = { App(device, Server(server.address), pages) }) {
      see("Barn")
      pages.start(Route.Settings)
      pages.go(Route.Setting(SettingsPage.Cameras))
      pages.go(Route.Edit(Editable.Camera, "barn"))
      type("Name", "Calving pen")
      waitUntil("something to lose", 20_000) { pages.unsaved }
      pages.back()
      press("Cancel")
      press("Save")
      assertEquals("Calving pen", sent<CameraChange>("PUT cameras/barn").name)
      waitUntil("the list again", 20_000) { pages.current == Route.Setting(SettingsPage.Cameras) }
    }
  }

  @Test
  fun theFirstPhoneGetsEveryAlertAndTheNextIsAsked() {
    server.watches()
    val chats = ArrayDeque(listOf(PairedChat("1", "Kim"), PairedChat("2", "Sam")))
    server.answer("POST telegram/pairings") { PairingLink("pairing", "alerts_bot", "https://t.me/alerts_bot?start=1", 0.0) }
    server.answer("POST telegram/pairings/pairing/poll") { PairingState(PairingState.Step.Connected, chats.removeFirst()) }
    server.answer("POST recipients") {
      val new = json.decodeFromString<RecipientChange>(it.body)
      val id = "${server.snapshot.recipients.size + 1}"
      server.snapshot = server.snapshot.copy(recipients = server.snapshot.recipients + Recipient(id, new.recipient.name, new.recipient.token, new.recipient.chat, new.recipient.quiet))
      Changed(id, server.snapshot)
    }
    fun saved() = server.asked.filter { it.call == "POST recipients" }.map { json.decodeFromString<RecipientChange>(it.body) }
    val pages = Pages(mutableStateListOf(Route.Live))
    shown(app = { App(device, Server(server.address), pages) }) {
      see("Barn")
      pages.start(Route.Settings)
      pages.go(Route.Setting(SettingsPage.Alerts))
      press("Connect a phone, group or channel")
      type("Token", "123:abc")
      press("Connect")
      waitUntil("the list again", 20_000) { pages.current == Route.Setting(SettingsPage.Alerts) }
      assertEquals(listOf(RecipientChange(NewRecipient("Kim", "123:abc", "1"), listOf("heat"), received = true)), saved())

      press("Connect a phone, group or channel")
      press("Connect")
      see("Alerts about")
      find(hasText("Heat") and isToggleable()).performClick()
      press("Save")
      waitUntil("the list again", 20_000) { pages.current == Route.Setting(SettingsPage.Alerts) }
      assertEquals(RecipientChange(NewRecipient("Sam", "123:abc", "2"), emptyList(), received = true), saved().last())
    }
  }

  @Test
  fun theFirstTimeEndsWithADetectorThatWatches() {
    server.snapshot = server.snapshot.copy(
      detectorPresets = listOf(DetectorPreset("cow-catcher", "Heat", emptyList(), "cow", asks = false)),
      kinds = listOf(cow.copy(recognition = null)),
      tasks = listOf(Task("cow", "cow-catcher", recognises = false, emptyList()), Task("cow", "cow", recognises = true, emptyList())),
    )
    server.answer("POST cameras/search") { FoundCameras(listOf(FoundCamera("http://192.168.1.20/onvif/device_service", "Bullet")), complete = true) }
    server.refuse("POST cameras/connect", Problem.CAMERA_LOGIN_REFUSED)
    server.answer("POST cameras/checks") { Check("1") }
    server.answer("POST cameras") {
      server.snapshot = server.snapshot.copy(cameras = listOf(barn.copy(detectors = emptyList())))
      Changed("barn", server.snapshot)
    }
    server.answer("PUT tasks") {
      server.snapshot = server.snapshot.copy(cameras = listOf(barn), detectors = listOf(heat), kinds = listOf(cow))
      Changed(null, server.snapshot)
    }
    server.answer("POST agrigate/search") { listOf(FoundAgrigate("http://192.168.1.30:8099", token = false)) }
    server.answer("PUT agrigate") {
      server.snapshot = server.snapshot.copy(agrigate = AgrigateAt("http://192.168.1.30:8099"))
      Changed(null, server.snapshot)
    }
    server.answer("GET agrigate") { AgrigateState(null, listOf(Place("Robot 1", "Milking robot", null, connected = true, last = null, cameras = emptyMap()))) }
    server.answer("POST monitoring/start") { Status(Status.State.Watching, on = true) }
    shown {
      see("Welcome. Which cameras are there?")
      // Every camera that is found is meant, and only one that wants a login is asked for it.
      press("Connect 1 camera")
      see("What is the login of this camera?")
      server.answer("POST cameras/connect") { CameraStream("rtsp://192.168.1.20/stream", emptyList(), null) }
      type("User name", "admin")
      type("Password", "p@ss")
      press("Connect")
      type("Name", "Barn")
      val asked = server.asked.filter { it.call == "POST cameras/connect" }.map { json.decodeFromString<CameraLogin>(it.body) }
      assertEquals(listOf("" to "", "admin" to "p@ss"), asked.map { it.username to it.password })
      press("Add 1 camera")
      assertEquals(CameraChange("Barn", "rtsp://192.168.1.20/stream", check = "1"), sent("POST cameras"))
      press("Next")
      see("What should it look for?")
      press("Heat")
      press("Recognise cows")
      press("Next")
      assertEquals(listOf(TaskChoice("cow-catcher", false, listOf("barn")), TaskChoice("cow", true, listOf("barn"))), sent("PUT tasks"))
      see("Identity providers")
      see("Found: 192.168.1.30")
      press("Connect")
      assertEquals(AgrigateAt("http://192.168.1.30:8099"), sent("PUT agrigate"))
      press("Robot 1")
      see("On which cameras can they be seen coming out of here?")
      press("Close")
      press("Start watching")
      see("Latest recordings")
    }
    assertTrue(server.asked.any { it.call == "POST monitoring/start" })
  }
}
