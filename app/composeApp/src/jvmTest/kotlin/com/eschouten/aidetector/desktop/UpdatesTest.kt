package com.eschouten.aidetector.desktop

import com.eschouten.aidetector.api.json
import com.eschouten.aidetector.api.repository
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import java.security.MessageDigest
import kotlin.io.encoding.Base64
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull

class UpdatesTest {
  /** What the installers' own tests sign, too. */
  @Serializable
  private data class Signed(val publicKey: String, val `package`: String, val envelope: JsonObject)

  private val signed = json.decodeFromString<Signed>(repository.resolve("distribution/fixtures/signed-update.json").readText())
  private val windows = "AI Detector Windows updates v1\n"

  @Test
  fun updatesAreOnlyTakenFromAListThatTheReleaseKeySignedForThisSystem() {
    val offered = assertNotNull(offered(signed.envelope.toString(), signed.publicKey, windows))
    val update = assertNotNull(offered.newerThan("1.0.0", previews = false))
    val content = Base64.decode(signed.`package`)
    assertEquals(content.size.toLong(), update.size)
    assertEquals(MessageDigest.getInstance("SHA-256").digest(content).toHexString(), update.sha256.lowercase())

    assertNull(offered(signed.envelope.toString(), signed.publicKey, "AI Detector macOS updates v1\n"), "for another system")
    assertNull(offered(signed.envelope.toString(), Base64.encode(ByteArray(32) { 7 }), windows), "by another key")
    val changed = JsonObject(signed.envelope + ("payload" to JsonPrimitive(Base64.encode("""{"Assets":[]}""".encodeToByteArray()))))
    assertNull(offered(changed.toString(), signed.publicKey, windows), "changed since")
    assertNull(offered("<html>", signed.publicKey, windows), "not a list")
  }

  private fun made(build: String, channel: String = "stable", type: String = "Full") = Offered("AIDetector", "v$build", type, "", "", 1, build, channel)

  @Test
  fun theNewestVersionThatWasMadeAfterThisOneIsOffered() {
    val offered = listOf(made("9.0.0"), made("10.0.0"), made("12.0.0", "preview"), made("11.0.0", type = "Delta"))
    fun newer(build: String, previews: Boolean) = offered.newerThan(build, previews)?.build
    assertEquals("10.0.0", newer("9.0.0", previews = false))
    assertEquals("12.0.0", newer("9.0.0", previews = true))
    assertNull(newer("12.0.0", previews = true))
    // Of a preview, an older release is no update.
    assertNull(newer("12.0.0", previews = false))
    assertNull(emptyList<Offered>().newerThan("1.0.0", previews = true))
  }
}
