package com.eschouten.aidetector.app

import com.eschouten.aidetector.MadeUp
import com.eschouten.aidetector.api.Api
import com.eschouten.aidetector.api.Doing
import com.eschouten.aidetector.api.PhoneAlert
import com.eschouten.aidetector.api.PhoneClip
import com.eschouten.aidetector.api.PhoneMessage
import com.eschouten.aidetector.api.Problem
import com.eschouten.aidetector.api.Server
import com.eschouten.aidetector.api.json
import java.io.File
import kotlin.io.path.createTempDirectory
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.time.Duration.Companion.minutes
import kotlin.time.Instant
import kotlinx.coroutines.runBlocking
import kotlinx.io.files.Path

/** What a phone keeps of the messages that it gets. */
class InboxTest {
  private val folder = createTempDirectory("inbox").toFile()
  private val inbox = open()

  @AfterTest
  fun clear() {
    folder.deleteRecursively()
  }

  private fun open(still: ((String) -> ByteArray?)? = null) = Inbox(Path(folder.path), still)

  private fun alert(number: Int, matter: Int = number) =
    PhoneAlert("$number", "$matter", "heat", "Heat", "Cow $number · In heat", "Barn", Instant.parse("2026-12-29T12:00:00Z") + number.minutes, rings = true, go = false)

  private fun Inbox.get(message: PhoneMessage, content: String = "") = take(json.encodeToString(message).encodeToByteArray() + "\n$content".encodeToByteArray())
  private fun String?.read() = File(this!!).readText()

  @Test
  fun alertsAreKeptWithTheirPictureAndClip() {
    inbox.get(alert(1), "a picture\nof a cow")
    inbox.get(alert(2))
    assertEquals(listOf("2", "1"), inbox.all.map { it.alert.event })
    assertEquals("a picture\nof a cow", inbox.all.last().picture.read())
    assertNull(inbox.all.last().clip)

    // Parts come in any order.
    listOf(2 to "c", 0 to "a", 1 to "b").forEach { (part, content) -> inbox.get(PhoneClip("1", part, 3), content) }
    assertEquals("abc", inbox.all.last().clip.read())
    // What is told of it again leaves the rest as it was.
    inbox.get(alert(1).copy(title = "Cow 412 · In heat"))
    val again = open().all
    assertEquals(inbox.all, again)
    assertEquals(listOf("Cow 412 · In heat", "a picture\nof a cow", "abc"), again.last().run { listOf(alert.title, picture.read(), clip.read()) })
  }

  @Test
  fun aClipCanComeBeforeItsAlert() {
    inbox.get(PhoneClip("1", 0, 1), "a clip")
    assertEquals(emptyList(), inbox.all)
    inbox.get(alert(1))
    assertEquals("a clip", inbox.all.single().clip.read())
    // Parts that nothing else comes of do not stay.
    inbox.get(PhoneClip("9", 0, 2), "half")
    inbox.get(alert(2))
    assertEquals(listOf("1", "2"), folder.list()!!.sorted())
  }

  @Test
  fun aPhoneThatCannotShowThePictureGetsOneOutOfTheClip() {
    val old = open { clip -> "still of ${File(clip).readText()}".encodeToByteArray() }
    old.get(alert(1), "a picture")
    assertNull(old.all.single().picture)
    old.get(PhoneClip("1", 0, 1), "a clip")
    assertEquals("still of a clip", old.all.single().picture.read())
  }

  @Test
  fun onlyTheNewestAreKept() {
    (1..103).forEach { inbox.get(alert(it), "a picture") }
    assertEquals(100, inbox.all.size)
    assertEquals(100, folder.list()!!.size)
    assertEquals("4", inbox.all.last().alert.event)
  }

  @Test
  fun whatANewerServerSendsIsLeftAlone() {
    assertNull(inbox.take("""{"type":"weather"}
      |rain""".trimMargin().encodeToByteArray()))
    assertEquals(emptyList(), inbox.all)
  }

  @Test
  fun whatAPersonSaidWaitsForTheServer() = runBlocking {
    listOf(alert(1), alert(2, matter = 1), alert(3)).forEach { inbox.get(it) }
    inbox.judge(alert(2, matter = 1), right = true)
    assertEquals(listOf(null, true, true), inbox.all.map { it.right })
    MadeUp().use { server ->
      server.refuse("GET recordings/event/1", "recording_gone")
      Api(Server(server.address)).use { api ->
        server.stop()
        assertEquals(Problem.NO_CONNECTION, assertFailsWith<Problem> { inbox.tell(api) }.code)
        server.start()
        open().tell(api)
      }
      val said = server.asked.single { it.call == "PUT attention" }.body
      assertEquals(Doing(listOf("text"), Doing.What.Right), json.decodeFromString(said))
    }
    // It is told once, and what is not recorded yet later.
    assertEquals(listOf(false, true, false), open().all.map { it.told })
  }
}
