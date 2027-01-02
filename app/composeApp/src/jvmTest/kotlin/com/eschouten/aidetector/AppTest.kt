package com.eschouten.aidetector

import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.test.ComposeUiTest
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.SemanticsMatcher
import androidx.compose.ui.test.SemanticsNodeInteraction
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.assertIsOff
import androidx.compose.ui.test.assertIsOn
import androidx.compose.ui.test.click
import androidx.compose.ui.test.hasAnyAncestor
import androidx.compose.ui.test.hasClickAction
import androidx.compose.ui.test.hasContentDescription
import androidx.compose.ui.test.hasScrollAction
import androidx.compose.ui.test.hasSetTextAction
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.isOn
import androidx.compose.ui.test.isToggleable
import androidx.compose.ui.test.onFirst
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextReplacement
import androidx.compose.ui.test.performTouchInput
import androidx.compose.ui.test.v2.runSkikoComposeUiTest
import com.eschouten.aidetector.api.Access
import com.eschouten.aidetector.api.AgrigateAt
import com.eschouten.aidetector.api.AgrigateState
import com.eschouten.aidetector.api.Attention
import com.eschouten.aidetector.api.By
import com.eschouten.aidetector.api.Camera
import com.eschouten.aidetector.api.CameraChange
import com.eschouten.aidetector.api.CameraLogin
import com.eschouten.aidetector.api.CameraStatus
import com.eschouten.aidetector.api.CameraStream
import com.eschouten.aidetector.api.CameraView
import com.eschouten.aidetector.api.Candidate
import com.eschouten.aidetector.api.Category
import com.eschouten.aidetector.api.Changed
import com.eschouten.aidetector.api.Check
import com.eschouten.aidetector.api.Coming
import com.eschouten.aidetector.api.Detector
import com.eschouten.aidetector.api.DetectorChange
import com.eschouten.aidetector.api.DetectorPreset
import com.eschouten.aidetector.api.Doing
import com.eschouten.aidetector.api.Fact
import com.eschouten.aidetector.api.Facts
import com.eschouten.aidetector.api.Filter
import com.eschouten.aidetector.api.Floor
import com.eschouten.aidetector.api.FoundAgrigate
import com.eschouten.aidetector.api.FoundCamera
import com.eschouten.aidetector.api.FoundCameras
import com.eschouten.aidetector.api.IdentityPreset
import com.eschouten.aidetector.api.Individual
import com.eschouten.aidetector.api.Kind
import com.eschouten.aidetector.api.Last
import com.eschouten.aidetector.api.LiveBox
import com.eschouten.aidetector.api.LiveFrame
import com.eschouten.aidetector.api.LiveIdentity
import com.eschouten.aidetector.api.LiveImage
import com.eschouten.aidetector.api.LookedFor
import com.eschouten.aidetector.api.MapCamera
import com.eschouten.aidetector.api.Matter
import com.eschouten.aidetector.api.Milestone
import com.eschouten.aidetector.api.Mode
import com.eschouten.aidetector.api.Named
import com.eschouten.aidetector.api.Naming
import com.eschouten.aidetector.api.NewConnection
import com.eschouten.aidetector.api.NewRecipient
import com.eschouten.aidetector.api.OutOfReach
import com.eschouten.aidetector.api.Overview
import com.eschouten.aidetector.api.Page
import com.eschouten.aidetector.api.Paired
import com.eschouten.aidetector.api.PairedChat
import com.eschouten.aidetector.api.PairingLink
import com.eschouten.aidetector.api.PairingRequest
import com.eschouten.aidetector.api.PairingState
import com.eschouten.aidetector.api.PhoneAlert
import com.eschouten.aidetector.api.PhoneAlerts
import com.eschouten.aidetector.api.PhoneDetectors
import com.eschouten.aidetector.api.PhoneMessage
import com.eschouten.aidetector.api.Place
import com.eschouten.aidetector.api.PresetChoice
import com.eschouten.aidetector.api.Problem
import com.eschouten.aidetector.api.Recipient
import com.eschouten.aidetector.api.RecipientChange
import com.eschouten.aidetector.api.Recognition
import com.eschouten.aidetector.api.RecognitionChange
import com.eschouten.aidetector.api.Recording
import com.eschouten.aidetector.api.Recovery
import com.eschouten.aidetector.api.Review
import com.eschouten.aidetector.api.Server
import com.eschouten.aidetector.api.SightingDetail
import com.eschouten.aidetector.api.Stage
import com.eschouten.aidetector.api.Status
import com.eschouten.aidetector.api.StatusTold
import com.eschouten.aidetector.api.Subscription
import com.eschouten.aidetector.api.Task
import com.eschouten.aidetector.api.Trouble
import com.eschouten.aidetector.api.Upstream
import com.eschouten.aidetector.api.Watched
import com.eschouten.aidetector.api.Who
import com.eschouten.aidetector.api.json
import com.eschouten.aidetector.app.Inbox
import com.eschouten.aidetector.app.Push
import com.eschouten.aidetector.texts.capital
import com.eschouten.aidetector.texts.clock
import com.eschouten.aidetector.texts.moment
import com.eschouten.aidetector.texts.today
import com.eschouten.aidetector.ui.HomeScreen
import com.eschouten.aidetector.ui.Nearby
import com.eschouten.aidetector.ui.NewerApp
import java.util.TimeZone
import java.util.concurrent.atomic.AtomicInteger
import kotlin.io.path.createTempDirectory
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlin.time.Clock
import kotlin.time.Duration.Companion.days
import kotlin.time.Duration.Companion.minutes
import kotlin.time.Duration.Companion.seconds
import kotlin.time.Instant
import kotlinx.coroutines.flow.flowOf
import kotlinx.datetime.DatePeriod
import kotlinx.datetime.LocalDateTime
import kotlinx.datetime.TimeZone.Companion.UTC
import kotlinx.datetime.TimeZone.Companion.currentSystemDefault
import kotlinx.datetime.minus
import kotlinx.datetime.toLocalDateTime
import kotlinx.io.files.Path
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
    "heat", "Heat", "cow", PresetChoice("cow-catcher"), brought = false, mapOf("barn" to Watched()), classes = emptyList(), recipients = emptyList(),
    alarm = false, app = false, connection = null, asks = false,
  )

  private val mounting = DetectorPreset("cow-catcher", "Heat", emptyList(), "cow", classes = emptyList(), asks = false)

  private val cow = Kind("cow", "cow", "a cow", "cows", "The barn", null, Recognition(PresetChoice("cow"), recognises = true, listOf("barn"), null), kept = true, agrigate = true)

  private val watching = Status(Status.State.Watching, on = true, cameras = listOf(CameraStatus("barn", CameraStatus.State.Watched)))

  private fun MadeUp.watches() {
    snapshot = snapshot.copy(cameras = listOf(barn), detectors = listOf(heat))
    status = watching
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

  /** Somebody or something on a picture, in the parts of it that they are from its left and top. */
  private fun ComposeUiTest.pressOn(what: String, x: Float, y: Float) = find(hasContentDescription(what)).performTouchInput { click(percentOffset(x, y)) }

  private fun ComposeUiTest.isGone(text: String) = waitUntil("no $text", 20_000) { onAllNodes(hasText(text) or hasContentDescription(text)).fetchSemanticsNodes().isEmpty() }

  private fun ComposeUiTest.type(field: String, text: String) = find((hasText(field) or hasContentDescription(field)) and hasSetTextAction()).performTextReplacement(text)

  /** What was sent with the only such call, once it was made. */
  private inline fun <reified T> ComposeUiTest.sent(call: String): T {
    waitUntil("$call among ${server.asked.map { it.call }}", 20_000) { server.asked.any { it.call == call } }
    return json.decodeFromString(server.asked.single { it.call == call }.body)
  }

  private fun seen(name: String?, vararg resembles: String) = LiveIdentity("cow", "a".repeat(32), name, resembles.map { Candidate(it, 0.8) })

  /** Somebody in the picture of the barn, a fifth of it from the left and a third from the top. */
  private fun inView(who: LiveIdentity) = LiveFrame("barn", "heat", 60.0, LiveImage(1000, 600), listOf(LiveBox(100, 100, 300, 300, "cow", 0.9, 1, emptyList(), who)))

  private fun recording(id: Int, stage: Stage = Stage.Unchecked, at: LocalDateTime = LocalDateTime(2026, 12, 23, 14, id)) =
    Recording("mounts/unvalidated/$id", "mounts", stage, at, 5.0, 0.8, emptyMap(), camera = "barn", media = emptyList())

  @Test
  fun aPhoneGetsInWithACodeAndKeepsItsKey() {
    server.watches()
    server.answer("POST pair") { Paired("the-key") }
    shown(wide = false, { PhoneApp(device) }) {
      type("Address", server.address.removePrefix("http://"))
      type("Code of six digits", "123 456")
      press("Connect")
      assertEquals(PairingRequest("123456", "Phone"), sent("POST pair"))
      see("All is quiet")
    }
    assertEquals(server.address to "the-key", device.kept("address") to device.kept("key"))
    assertEquals("the-key", server.asked.last { it.call == "GET snapshot" }.key)
  }

  @Test
  fun aPhoneGetsInWithAScanOfTheCode() {
    server.watches()
    server.answer("POST pair") { Paired("the-key") }
    val scanned = mutableListOf(null, "https://example.com", "${server.address}/#connect=123456")
    device.scan = { scanned.removeFirst() }
    shown(wide = false, { PhoneApp(device) }) {
      press("Scan the code")
      press("Scan the code")
      see("That is not the code. Check it again.")
      press("Scan the code")
      see("All is quiet")
      assertEquals(PairingRequest("123456", "Phone"), sent("POST pair"))
    }
    assertEquals(server.address to "the-key", device.kept("address") to device.kept("key"))
  }

  @Test
  fun aPhoneFindsTheComputersOnItsNetwork() {
    server.watches()
    server.answer("POST pair") { Paired("the-key") }
    device.nearby = flowOf(Nearby(listOf("not-there.invalid", "127.0.0.1"), server.port))
    shown(wide = false, { PhoneApp(device) }) {
      see("Found on your network")
      type("Code of six digits", "123456")
      press("Connect")
      see("All is quiet")
    }
    assertEquals(server.address, device.kept("address"))
  }

  @Test
  fun aComputerWithAnotherAddressIsFoundAgain() {
    server.watches()
    device.keep("address", "http://not-there.invalid")
    device.keep("key", "the-key")
    device.nearby = flowOf(Nearby(listOf("127.0.0.1"), server.port))
    shown(wide = false, { PhoneApp(device) }) { see("All is quiet") }
    assertEquals(server.address, device.kept("address"))
    assertEquals("the-key", server.asked.last { it.call == "GET snapshot" }.key)
  }

  // ---- a phone that is not always at home -------------------------------------------------

  /** Brings alerts to a phone, whose person lets the app show them or not. */
  private class Bringing(private val allows: Boolean = true) : Push {
    override val inbox = Inbox(Path(createTempDirectory("inbox").toString()))
    override var opened by mutableStateOf<String?>(null)
    override suspend fun allowed() = allows
    override suspend fun subscribe(key: String) = Subscription("https://push.example/$key", "p", "a")
    override fun unsubscribe() = Unit
  }

  private fun paired() {
    device.keep("address", server.address)
    device.keep("key", "the-key")
  }

  private fun MadeUp.alertsPhones() {
    watches()
    var on = false
    fun now(to: Boolean): Changed {
      on = to
      snapshot = snapshot.copy(phones = if (to) listOf("Phone") else emptyList(), detectors = listOf(heat.copy(app = to)))
      return Changed(null, snapshot)
    }
    answer("GET phone") { PhoneAlerts("its-key", on) }
    answer("PUT phone") { now(true) }
    answer("DELETE phone") { now(false) }
  }

  @Test
  fun aPhoneAsksForItsAlertsByItselfUntilAPersonTurnsThemOff() {
    server.alertsPhones()
    paired()
    device.push = Bringing()
    shown(wide = false, { PhoneApp(device) }) {
      assertEquals(Subscription("https://push.example/its-key", "p", "a"), sent("PUT phone"))
      press("Settings")
      press("Who gets the alerts")
      find(isToggleable() and isOn()).performClick()
      waitUntil("it is off", 20_000) { server.asked.any { it.call == "DELETE phone" } }
      see("Nobody gets an alert. What is found is only recorded.")
    }
    shown(wide = false, { PhoneApp(device) }) {
      see("All is quiet")
      waitForIdle()
    }
    assertEquals(1, server.asked.count { it.call == "PUT phone" })
  }

  @Test
  fun aPhoneThatDoesNotLetTheAppShowAlertsSaysSo() {
    server.alertsPhones()
    paired()
    device.push = Bringing(allows = false)
    shown(wide = false, { PhoneApp(device) }) {
      press("Settings")
      press("Who gets the alerts")
      find(isToggleable()).performClick()
      see("This phone does not let AI Detector show alerts.")
    }
    assertEquals(0, server.asked.count { it.call == "PUT phone" })
  }

  @Test
  fun anAlertIsSeenAndAnsweredWhereTheServerDoesNotAnswer() {
    server.watches()
    paired()
    val push = Bringing()
    device.push = push
    val alert = PhoneAlert("event", "matter", "heat", "Heat", "Cow 412 · In heat", "Barn", Clock.System.now(), rings = true, go = false)
    push.inbox.take(json.encodeToString<PhoneMessage>(alert).encodeToByteArray() + '\n'.code.toByte())
    server.stop()
    server.answer("GET recordings/event/event") { recording(1) }
    shown(wide = false, { PhoneApp(device) }) {
      see("Alerts on this phone")
      press("Cow 412 · In heat")
      press("Correct")
      see("AI Detector hears this as soon as this phone is on its network.")
      server.start()
      assertEquals(Doing(listOf("mounts/unvalidated/1"), Doing.What.Right), sent("PUT attention"))
      isGone("AI Detector hears this as soon as this phone is on its network.")
      press("Show the recording")
      see("Recordings")
    }
    assertEquals(null, push.opened)
  }

  @Test
  fun thePhonesCanGetAlertsOfSomeOfWhatIsLookedFor() {
    server.watches()
    val both = listOf(heat.copy(app = true), heat.copy(id = "calving", name = "Calving", app = true))
    server.snapshot = server.snapshot.copy(detectors = both, phones = listOf("Kim", "Robin"))
    shown(wide = false) {
      press("Settings")
      press("Who gets the alerts")
      press("Kim, Robin")
      find(hasText("Calving") and isToggleable()).performClick()
      press("Save")
      assertEquals(PhoneDetectors(listOf("heat")), sent("PUT phone/detectors"))
    }
  }

  @Test
  fun theAppOfAPhoneGoesAlongWithTheVersionOfItsServer() {
    server.watches()
    paired()
    val fetched = mutableListOf<Pair<String, String>>()
    var takes = false
    device.newerApp = object : NewerApp {
      override var ready by mutableStateOf(false)
      override suspend fun fetch(version: String, address: String) {
        fetched += version to address
        ready = true
      }
      override suspend fun install() {
        if (!takes) throw Problem(Problem.NOT_UPDATED)
        ready = false
      }
    }
    shown(wide = false, { PhoneApp(device) }) {
      see("There is a new version of this app")
      press("Update now")
      see("The phone did not take the new version.")
      takes = true
      press("Update now")
      isGone("There is a new version of this app")
    }
    assertEquals("2.0.0" to "https://github.com/ESchouten/ai-detector/releases/download/v2.0.0/AI-Detector-2.0.0-android.apk", fetched.first())
  }

  @Test
  fun anAndroidPhoneIsToldInItsBrowserOfTheAppThatGoesWithARelease() {
    server.watches()
    device.homeScreen = HomeScreen.Android
    server.answer("GET access") { Access(Access.Device.Unpaired, "2.1.0", preview = false) }
    shown(wide = false) {
      see("There is an app for this phone")
      press("Download")
      assertEquals("https://github.com/ESchouten/ai-detector/releases/download/v2.1.0/AI-Detector-2.1.0-android.apk", device.opened.single())
    }
    // A preview and a build of one's own have none.
    for (version in listOf("0.0.163", "main")) {
      server.answer("GET access") { Access(Access.Device.Unpaired, version, preview = true) }
      shown(wide = false) { see("Open the menu of the browser (⋮) and tap Add to home screen.") }
    }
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
      see("All is quiet")
    }
  }

  @Test
  fun whatHappensMeanwhileShowsByItself() {
    server.watches()
    shown {
      see("1 camera is watching.")
      server.change(server.snapshot.copy(cameras = listOf(barn.copy(name = "Calving pen"))))
      see("Calving pen")
      server.tell(StatusTold(Status(Status.State.Failed, on = true, Trouble("detector_not_ready"), failing = true)))
      see("Not watching")

      server.status = watching
      server.stop()
      see("No connection")
      server.start()
      see("All is quiet")
    }
  }

  // ---- what asks for a person -------------------------------------------------------------

  private val heatOf412 = Matter(
    "In heat", "cow", listOf(Who("412", listOf("Inseminated 21 days ago"))), emptyList(), canBe = emptyList(), Matter.State.Open, goesOn = true, go = false,
    best = null, LocalDateTime(2026, 12, 23, 14, 1), LocalDateTime(2026, 12, 23, 14, 2),
    listOf("mounts/unvalidated/2", "mounts/unvalidated/1"), recording(2), by = null, at = null, again = null,
  )

  private fun Matter.done(state: Matter.State) = copy(state = state, by = By(you = true, null), at = Clock.System.now())

  private fun MadeUp.said() = asked.filter { it.call == "PUT attention" }.map { json.decodeFromString<Doing>(it.body) }

  @Test
  fun whatSomebodyMakesOfItIsSaidWithAButtonAndCanBeTakenBack() {
    server.watches()
    server.snapshot = server.snapshot.copy(kinds = listOf(cow))
    val open = Attention(listOf(heatOf412), emptyList(), emptyList(), heldBack = 0)
    server.answer("GET attention") { open }
    server.answer("PUT attention") {
      if (json.decodeFromString<Doing>(it.body).state == null) open
      else Attention(emptyList(), listOf(heatOf412.done(Matter.State.Wrong)), emptyList(), heldBack = 0)
    }
    shown(wide = false) {
      see("1 cow needs attention")
      see("Inseminated 21 days ago")
      press("Not right")
      see("In heat, false alarm")
      see("All is quiet")
      press("Undo")
      see("1 cow needs attention")
      assertEquals(listOf(Doing(heatOf412.recordings, Doing.What.Wrong), Doing(heatOf412.recordings, null)), server.said())
    }
  }

  @Test
  fun whatIsToComeIsToldAndWhomAnUnknownOneCanBe() {
    server.watches()
    // Nobody is recognised here.
    server.snapshot = server.snapshot.copy(agrigate = AgrigateAt("http://farm:8099"), kinds = listOf(cow.copy(recognition = null)))
    val herd = (401..409).map { Who("$it", listOf("Thu 7 Jan"), last = Last("barn", Clock.System.now() - 12.5.minutes).takeIf { _ -> it == 409 }) }
    val calving = heatOf412.copy(called = "Calving", who = emptyList(), canBe = herd.take(1))
    server.answer("GET attention") { Attention(listOf(calving), emptyList(), listOf(Coming("Expected to calve", "cow", herd)), heldBack = 0) }
    server.answer("GET individuals/cow") { Overview(emptyList(), emptyList(), emptyList(), onlySuggested = null) }
    server.answer("GET attention/cow/409") { emptyList<Matter>() }
    server.answer("GET individuals/cow/facts/409") { Facts(listOf(Fact("Lactation number", "3")), emptyList(), since = null) }
    shown(wide = false) {
      see("It can be one of these")
      see("401?")
      isGone("409")
      press("Expected to calve")
      see("Barn, 12 min ago")
      press("409")
      see("Lactation number")
      see("Expected to calve")
    }
  }

  @Test
  fun thoseThatNobodyKnowsAreLookedThroughByTheirPictures() {
    server.watches()
    server.snapshot = server.snapshot.copy(kinds = listOf(cow))
    fun nameless(id: Int) = recording(id).let { heatOf412.copy(who = emptyList(), since = it.start, recordings = listOf(it.id), latest = it) }
    var now = listOf(3, 2, 1).map(::nameless)
    server.answer("GET attention") { Attention(now, emptyList(), emptyList(), heldBack = 0) }
    server.answer("PUT attention") {
      val said = json.decodeFromString<Doing>(it.body).recordings
      now = now.filter { matter -> matter.recordings.first() !in said }
      Attention(now, emptyList(), emptyList(), heldBack = 0)
    }
    shown(wide = false) {
      see("3 alerts need attention")
      see("3 times")
      press("Wed 14:02")
      see("${capital(moment(recording(2).start))} · Barn")
      press("Correct")
      see("2 alerts need attention")
      see("${capital(moment(recording(3).start))} · Barn")
      press("All seen")
      see("All is quiet")
      assertEquals(
        listOf(Doing(listOf("mounts/unvalidated/2"), Doing.What.Right), Doing(listOf("mounts/unvalidated/3", "mounts/unvalidated/1"), Doing.What.Seen)),
        server.said(),
      )
    }
  }

  @Test
  fun whatCannotWaitComesOverEverythingAtNight() {
    val here = TimeZone.getDefault()
    // Where it is two o'clock at night now, at most twelve hours from Greenwich.
    val offset = (38 - Clock.System.now().toLocalDateTime(UTC).hour) % 24 - 12
    TimeZone.setDefault(TimeZone.getTimeZone("GMT%+03d:00".format(offset)))
    try {
      server.watches()
      val now = Clock.System.now()
      // By the clock of the computer, which is a little ahead of the phone's.
      val at = (now + 40.seconds).toLocalDateTime(currentSystemDefault())
      val calving = heatOf412.copy(
        called = "Is calving", who = emptyList(), go = true, since = at, last = at, latest = recording(2, at = at),
      )
      server.answer("GET attention") { Attention(listOf(calving), emptyList(), emptyList(), heldBack = 0) }
      server.answer("PUT attention") { Attention(listOf(calving.copy(state = Matter.State.Later, again = now + 15.minutes)), emptyList(), emptyList(), heldBack = 0) }
      shown(wide = false) {
        press("Seen")
        isGone("Again in 15 min")
        see("1 alert needs attention")
        assertTrue(server.asked.none { it.call == "PUT attention" })
      }
      shown(wide = false) {
        press("Again in 15 min")
        see("It rings again at ${clock((now + 15.minutes).toLocalDateTime(currentSystemDefault()).time)}.")
        assertEquals(Doing(calving.recordings, Doing.What.Later), sent("PUT attention"))
        press("Back")
        isGone("Back")
        see("1 alert needs attention")
      }
    } finally {
      TimeZone.setDefault(here)
    }
  }

  @Test
  fun whoChecksRecordingsGoesFromOneToTheNext() {
    server.watches()
    var recordings = (1..3).map { recording(it) }.reversed()
    server.answer("GET recordings/categories") { listOf(Category("mounts", listOf("heat"))) }
    server.answer("GET recordings") { Page(recordings, recordings.size, null, 0) }
    recordings.forEach { recording ->
      server.answer("GET recordings/${recording.id}") { recordings.first { it.id == recording.id } }
      server.answer("PUT recordings/${recording.id}/review") {
        recording.copy(stage = Stage.Right, review = Review(true, Review.Reviewer.App)).also { checked -> recordings = recordings.map { if (it.id == checked.id) checked else it } }
      }
    }
    fun moment(id: Int) = Route.Site(View.Moment("mounts/unvalidated/$id"))
    val pages = Pages(mutableStateListOf(Route.Today, Route.Recordings(Filter(stage = Stage.Unchecked)), moment(3)))
    shown(app = { App(device, Server(server.address), pages) }) {
      // It is called as the detector that records there, and not as the folder.
      see("Heat")
      see("Is this right?")
      press("Correct")
      assertEquals("""{"right":true}""", sent<JsonObject>("PUT recordings/mounts/unvalidated/3/review").toString())
      waitUntil("the next one", 20_000) { pages.current == moment(2) }
    }
  }

  // ---- who they are -----------------------------------------------------------------------

  @Test
  fun somebodyOnTheLivePictureGetsAName() {
    server.watches()
    server.snapshot = server.snapshot.copy(kinds = listOf(cow))
    val who = seen(null, "412")
    server.answer("GET individuals/cow/sightings/${who.sighting}") {
      SightingDetail(who.sighting, Instant.parse("2026-12-23T13:05:00Z"), 0, null, emptyList(), emptyList())
    }
    server.answer("POST individuals/cow/name") { Named("233") }
    server.tell(inView(who))
    shown {
      see("1 cow in view")
      // On a small picture a tap opens the camera, whoever is there.
      pressOn("412?", 0.2f, 1f / 3)
      see("Looks for: Heat")
      pressOn("412?", 0.2f, 1f / 3)
      see("Is this cow 412?")
      press("No")
      type("Name or number", " 233 ")
      press("Save")
      assertEquals(Naming(listOf(who.sighting), "233", confirmed = false), sent("POST individuals/cow/name"))
    }
  }

  @Test
  fun whoIsLookedForShowsOnTheirCameraAndElseWhereTheyWereLast() {
    server.watches()
    val yard = Camera("yard", "Yard", "rtsp://192.168.1.21/stream", null, listOf("heat"))
    server.snapshot = server.snapshot.copy(cameras = listOf(barn, yard), kinds = listOf(cow.copy(recognition = cow.recognition!!.copy(cameras = listOf("barn", "yard")))))
    val yesterday = Clock.System.now() - 1.days
    server.answer("GET individuals/cow") {
      val all = listOf("41", "412", "87").map { Individual(it, listOf(it), emptyList(), days = 5, provided = false, Last("yard", yesterday)) }
      Overview(all, emptyList(), emptyList(), onlySuggested = null)
    }
    shown(wide = false) {
      press("Cows")
      type("Number", "9")
      see("Nobody has this name.")
      type("Number", "41")
      isGone("87")
      press("412")
      see("Last seen: yesterday ")
      server.tell(inView(seen("412")))
      see("Now on Barn.")
      see("Follows 412, live")
      press("Back")
      press("The barn")
      see("1 cow in view")
      press("Barn")
      pressOn("412", 0.2f, 1f / 3)
      see("Follows 412, live")
    }
  }

  @Test
  fun thePageOfOneShowsWhatAnotherSystemKnowsInTheWordsOfTheirKind() {
    server.watches()
    server.snapshot = server.snapshot.copy(agrigate = AgrigateAt("http://farm:8099"), kinds = listOf(cow))
    server.answer("GET individuals/cow") { Overview(listOf(Individual("412", listOf("41"), emptyList(), days = 5, provided = true, last = null)), emptyList(), emptyList(), onlySuggested = null) }
    val calved = today().minus(DatePeriod(days = 72))
    server.answer("GET individuals/cow/facts/412") {
      Facts(listOf(Fact("Lactation number", "3")), listOf(Milestone("Last calving", calved), Milestone("Inseminated", today())), since = "Since calving")
    }
    shown(wide = false) {
      press("Cows")
      press("412")
      see("Lactation number")
      see("Since calving")
      see("Last calving")
      see("Inseminated")
    }
  }

  @Test
  fun aPictureTooSmallToReadInIsSaidWhereItsCameraIsChosen() {
    server.watches()
    val reads = Recognition(PresetChoice("cow"), recognises = true, listOf("barn"), reading = listOf("barn"))
    server.snapshot = server.snapshot.copy(kinds = listOf(cow.copy(recognition = reads)), identityPresets = listOf(IdentityPreset("cow", "cow", emptyList(), watches = false)))
    server.status = watching.copy(cameras = listOf(CameraStatus("barn", CameraStatus.State.Watched, picture = "640 × 360")))
    shown(wide = false) {
      press("Settings")
      press("Recognise cows")
      see("This camera gives a picture of 640 × 360, usually too small")
      server.tell(StatusTold(watching.copy(cameras = listOf(CameraStatus("barn", CameraStatus.State.Watched, picture = "2560 × 1440")))))
      waitUntil("no warning", 20_000) { onAllNodes(hasText("This camera gives", substring = true)).fetchSemanticsNodes().isEmpty() }
    }
  }

  @Test
  fun whatAgrigateLostIsSaidAtTheStartAndShowsAmongItsConnections() {
    server.watches()
    server.snapshot = server.snapshot.copy(agrigate = AgrigateAt("http://farm:8099"), kinds = listOf(cow))
    server.status = watching.copy(state = Status.State.Degraded, outOfReach = listOf(OutOfReach("Lely T4C", refused = true)))
    server.answer("GET agrigate") {
      val t4c = Upstream("Lely T4C", connected = false, Upstream.Fault.Refused, "HTTP 401")
      AgrigateState(null, listOf(t4c, Upstream("Robot 1", connected = true, fault = null, said = null)), emptyList())
    }
    val lost = "Agrigate cannot connect to Lely T4C. The login is not accepted. Change it in Agrigate."
    shown(wide = false) {
      see(lost)
      press("More about this")
      see("What needs attention")
      press(lost)
      see("The login is not accepted. Change it in Agrigate.\nHTTP 401")
      see("Works.")
      see("Agrigate has no place yet where it knows who is there.")
    }
  }

  @Test
  fun theFloorPlanIsThereOnceCamerasSeeTheSameFloor() {
    server.watches()
    val above = MapCamera(CameraView(focal = 1.2, bend = 0.0, tilt = 1.5, roll = 0.0, height = 4.0, x = 4.0, y = 4.0, turn = 0.0), emptyList())
    shown {
      see("Barn")
      isGone("Floor plan")
    }
    server.answer("GET maps") { listOf(Floor("cow", "map.webp", 0.0, 8.0, 8.0, 1.6, 0.8, mapOf("barn" to above))) }
    val boxes = listOf(LiveBox(400, 200, 600, 400, "cow", 0.9, 1, emptyList(), seen("412")), LiveBox(100, 200, 300, 400, "cow", 0.9, 2, emptyList(), seen(null, "87").copy(sighting = "b".repeat(32))))
    shown {
      press("Floor plan")
      see("The floor that these cameras see, from above")
      server.tell(LiveFrame("barn", "heat", 60.0, LiveImage(1000, 600), boxes))
      see("412, 87?")
    }
  }

  // ---- how it is set up -------------------------------------------------------------------

  @Test
  fun whatACameraLooksForIsChosenAtThatCamera() {
    server.watches()
    val tasks = listOf(Task("cow", "cow-catcher", listOf("barn")), Task("cow", null, listOf("pen")))
    server.snapshot = server.snapshot.copy(detectorPresets = listOf(mounting), kinds = listOf(cow), tasks = tasks)
    server.answer("PUT tasks") {
      server.snapshot = server.snapshot.copy(tasks = listOf(tasks.first(), Task("cow", null, listOf("pen", "barn"))))
      Changed(null, server.snapshot)
    }
    shown {
      press("Barn")
      press("Looks for: Heat")
      find(hasText("Recognise cows") and isToggleable()).assertIsOff().performClick()
      assertEquals(listOf(Task("cow", null, listOf("pen", "barn"))), sent("PUT tasks"))
      find(hasText("Recognise cows") and isToggleable() and isOn())
    }
  }

  @Test
  fun aPresetWithAnotherModeSaysWhatThatDoes() {
    server.watches()
    val trial = Mode("two-cows", "Two cows", "Two cows is a trial.")
    server.snapshot = server.snapshot.copy(detectorPresets = listOf(mounting.copy(modes = listOf(trial))))
    val pages = Pages(mutableStateListOf(Route.Today, Route.Edit(Editable.Detector, "heat")))
    shown(app = { App(device, Server(server.address), pages) }) {
      see("Two cows is a trial.")
      press("Two cows")
      press("Save")
      waitUntil("the choice", 20_000) { server.asked.any { it.call == "PUT detectors/heat" } }
      assertEquals(PresetChoice("cow-catcher", "two-cows"), sent<DetectorChange>("PUT detectors/heat").preset)
    }
  }

  @Test
  fun settingsThatWereChangedAreKeptUntilAPersonUndoesThat() {
    server.watches()
    server.snapshot = server.snapshot.copy(detectors = listOf(heat.copy(changed = listOf("yolo.confidence", "include_video"))))
    val pages = Pages(mutableStateListOf(Route.Today, Route.Edit(Editable.Detector, "heat")))
    shown(app = { App(device, Server(server.address), pages) }) {
      see("Changed under Settings as text: yolo.confidence, include_video. Everything else follows the preset.")
      find(hasText("Keep changed settings") and isToggleable()).assertIsOn()
      press("Keep changed settings")
      press("Save")
      waitUntil("the change", 20_000) { server.asked.any { it.call == "PUT detectors/heat" } }
      assertTrue(sent<DetectorChange>("PUT detectors/heat").undoChanges)
    }
  }

  @Test
  fun aDriverThatIsTooOldIsAskedToBeUpdatedWhileItWatches() {
    server.watches()
    server.status = watching.copy(notice = Status.OLD_DRIVER)
    shown {
      see("All is quiet")
      see("The NVIDIA driver of the computer is too old to use its card fully. Install the newest one from nvidia.com.")
    }
  }

  @Test
  fun whatADetectorLooksForIsChosenFromWhatItsModelKnows() {
    server.watches()
    val tail = LookedFor("tail_up", "Raised tail", on = false, hint = true)
    val known = listOf(tail, LookedFor("calf", "Calf", on = true, hint = false), LookedFor("legs", "Legs of the calf", on = false, hint = false))
    val calving = Detector(
      "calving", "Calving", "cow", PresetChoice("calving-catcher"), brought = false, mapOf("barn" to Watched()), known, emptyList(), alarm = false, app = false, connection = null, asks = false,
    )
    server.snapshot = server.snapshot.copy(
      detectors = listOf(calving), detectorPresets = listOf(mounting, DetectorPreset("calving-catcher", "Calving", listOf(Mode("low-power", "Low Power")), "cow", known, asks = false)),
    )
    val night = recording(1).copy(detector = "calving", confidences = mapOf("tail_up" to 0.8))
    server.answer("GET recordings/categories") { listOf(Category("mounts", listOf("calving"))) }
    server.answer("GET recordings") { Page(listOf(night, recording(2).copy(detector = "calving", confidences = mapOf("tail_up" to 0.8, "calf" to 0.9))), 2, null, 0) }
    val pages = Pages(mutableStateListOf(Route.Today, Route.Recordings(Filter()), Route.Edit(Editable.Detector, "calving")))
    shown(app = { App(device, Server(server.address), pages) }) {
      // It looks for one of them at least.
      find(hasText("Calf") and isToggleable()).assertIsOn().assertIsNotEnabled()
      press("Raised tail")
      press("Calf")
      press("Lighter")
      press("Save")
      val saved = sent<DetectorChange>("PUT detectors/calving")
      assertEquals(PresetChoice("calving-catcher", "low-power") to setOf("calf", "legs"), saved.preset to saved.classesOff)
      // Only a raised tail is no calving yet.
      waitUntil("the recordings", 20_000) { pages.current is Route.Recordings }
      see("Raised tail")
      see("Calving")
    }
  }

  @Test
  fun recognisingIsTriedOutByWhoTurnsItOnInTheSettings() {
    server.watches()
    val off = cow.copy(recognition = null)
    server.snapshot = server.snapshot.copy(kinds = listOf(off), identityPresets = listOf(IdentityPreset("cow", "cow", emptyList(), watches = true)))
    server.answer("PUT recognition") {
      server.snapshot = server.snapshot.copy(kinds = listOf(cow))
      Changed(null, server.snapshot)
    }
    server.answer("DELETE recognition/cow") {
      server.snapshot = server.snapshot.copy(kinds = listOf(off))
      Changed(null, server.snapshot)
    }
    server.answer("POST agrigate/search") { listOf(FoundAgrigate("http://192.168.1.30:8099", token = false)) }
    server.answer("PUT agrigate") {
      server.snapshot = server.snapshot.copy(agrigate = AgrigateAt("http://192.168.1.30:8099"))
      Changed(null, server.snapshot)
    }
    server.answer("GET agrigate") { AgrigateState(null, emptyList(), listOf(Place("Robot 1", "Milking robot", null, connected = true, last = null, cameras = emptyMap()))) }
    val switch = hasContentDescription("Recognise cows") and isToggleable()
    shown {
      see("All is quiet")
      isGone("Cows")
      press("Settings")
      see("Still being tried out")
      // It is of use without that too, but then it names nobody.
      press("Agrigate")
      see("The app then shows what is coming up")
      assertEquals(0, onAllNodes(hasText("so cows get their name", substring = true)).fetchSemanticsNodes().size)
      find(switch).assertIsOff().performScrollTo().performClick()
      press("Start recognising")
      assertEquals(RecognitionChange(PresetChoice("cow"), mapOf("barn" to Watched())), sent("PUT recognition"))
      see("Stop recognising")
      see("Cows")

      // The list stands beside each of its pages.
      press("Agrigate")
      see("Found: 192.168.1.30")
      press("Connect")
      assertEquals(AgrigateAt("http://192.168.1.30:8099"), sent("PUT agrigate"))
      press("Robot 1")
      see("On which cameras can they be seen coming out of here?")
      press("Close")
      isGone("On which cameras can they be seen coming out of here?")

      find(switch).assertIsOn().performScrollTo().performClick()
      see("Stop recognising cows?")
      press("Stop")
      isGone("Robot 1")
      find(switch).assertIsOff()
    }
  }

  @Test
  fun googleIsAskedThroughTheModelsThatTheServerKnows() {
    server.watches()
    server.answer("POST connections") { Changed("google", server.snapshot) }
    shown(app = { App(device, Server(server.address), Pages(mutableStateListOf(Route.Today, Route.Edit(Editable.Ai)))) }) {
      type("Key", "secret")
      press("Try it and save")
      val google = NewConnection("Google Gemini", server.snapshot.googleModels, "secret")
      assertEquals(google, sent("POST connections/test"))
      assertEquals(google, sent("POST connections"))
    }
  }

  @Test
  fun whatWasTypedIsNotLostByLeavingThePage() {
    server.watches()
    val pages = Pages(mutableStateListOf(Route.Today, Route.Settings, Route.Setting(SettingsPage.Cameras), Route.Edit(Editable.Camera, "barn")))
    shown(app = { App(device, Server(server.address), pages) }) {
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
  fun camerasAreLookedAtInTurnsAndOnceMoreWhenSomebodyTookLongToNameThem() {
    server.watches()
    server.answer("POST cameras/search") { FoundCameras(List(5) { FoundCamera("http://192.168.1.3$it/onvif/device_service", "Camera $it") }, complete = true) }
    server.answer("POST cameras/connect") { CameraStream("rtsp" + json.decodeFromString<CameraLogin>(it.body).address.removePrefix("http"), emptyList(), null) }
    val (looking, most) = AtomicInteger() to AtomicInteger()
    val checks = AtomicInteger()
    server.answer("POST cameras/checks") {
      most.accumulateAndGet(looking.incrementAndGet(), ::maxOf)
      Thread.sleep(100)
      looking.decrementAndGet()
      Check("${checks.incrementAndGet()}")
    }
    server.answer("POST cameras") {
      if (json.decodeFromString<CameraChange>(it.body).check!!.toInt() <= 5) throw Problem(Problem.CAMERA_CHECK_AGAIN)
      Changed("barn", server.snapshot)
    }
    val pages = Pages(mutableStateListOf(Route.Today, Route.Settings, Route.Setting(SettingsPage.Cameras), Route.Edit(Editable.Camera)))
    shown(app = { App(device, Server(server.address), pages) }) {
      press("Connect 5 cameras")
      press("Add 5 cameras")
      waitUntil("the list again", 20_000) { pages.current == Route.Setting(SettingsPage.Cameras) }
    }
    assertEquals(2, most.get())
    val saved = server.asked.filter { it.call == "POST cameras" }.map { json.decodeFromString<CameraChange>(it.body) }
    assertEquals(List(5) { "Camera $it" }, saved.filter { it.check!!.toInt() > 5 }.map { it.name })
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
    val pages = Pages(mutableStateListOf(Route.Today, Route.Settings, Route.Setting(SettingsPage.Alerts)))
    shown(app = { App(device, Server(server.address), pages) }) {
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
  fun whoHasNoAgrigateIsShownWhereToGetIt() {
    server.watches()
    server.snapshot = server.snapshot.copy(kinds = listOf(cow))
    server.answer("POST agrigate/search") { emptyList<FoundAgrigate>() }
    shown {
      press("Settings")
      press("Agrigate")
      press("No Agrigate yet? Download it here")
      waitUntil { device.opened.isNotEmpty() }
      assertEquals(listOf("https://github.com/ESchouten/agrigate/releases/latest"), device.opened.toList())
      press("Connect")
      server.answer("POST agrigate/search") { listOf(FoundAgrigate("http://192.168.1.30:8099", token = false)) }
      press("Look for it on the network")
      see("192.168.1.30")
      isGone("No Agrigate yet? Download it here")
    }
  }

  @Test
  fun theFirstTimeEndsWithADetectorThatWatches() {
    server.snapshot = server.snapshot.copy(
      detectorPresets = listOf(mounting), kinds = listOf(cow.copy(recognition = null)), tasks = listOf(Task("cow", "cow-catcher", emptyList())),
    )
    server.answer("POST cameras/search") { FoundCameras(listOf(FoundCamera("http://192.168.1.20/onvif/device_service", "Bullet")), complete = true) }
    server.refuse("POST cameras/connect", Problem.CAMERA_LOGIN_REFUSED)
    server.answer("POST cameras/checks") { Check("1") }
    server.answer("POST cameras") {
      server.snapshot = server.snapshot.copy(cameras = listOf(barn.copy(detectors = emptyList())))
      Changed("barn", server.snapshot)
    }
    server.answer("PUT tasks") {
      server.snapshot = server.snapshot.copy(cameras = listOf(barn), detectors = listOf(heat))
      Changed(null, server.snapshot)
    }
    server.answer("POST monitoring/start") { watching }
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
      press("Next")
      assertEquals(listOf(Task("cow", "cow-catcher", listOf("barn"))), sent("PUT tasks"))
      press("Start watching")
      see("All is quiet")
    }
    assertTrue(server.asked.any { it.call == "POST monitoring/start" })
  }
}
