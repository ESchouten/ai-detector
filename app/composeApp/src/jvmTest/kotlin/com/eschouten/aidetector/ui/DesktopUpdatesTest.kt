package com.eschouten.aidetector.ui

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.io.File
import java.security.KeyPairGenerator
import java.security.Signature
import java.util.Base64
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertNull

class DesktopUpdatesTest {
  private fun asset(version: String, build: String, channel: String, type: String = "Full") = DesktopUpdates.Asset(
    "AIDetector", version, type, "https://example.invalid/AIDetector-$version-full.nupkg", "a".repeat(64), 1000, build, channel)

  private val feed = listOf(
    asset("1.1.0", "40.0.0", "stable"),
    asset("1.1.0", "40.0.0", "stable", type = "Delta"),
    asset("0.0.41", "41.0.0", "preview"),
    asset("1.2.0", "42.0.0", "stable"),
    asset("0.0.43", "43.0.0", "preview"),
  )

  @Test
  fun aReleaseIsTheNewestReleaseBuiltLater() {
    assertEquals("1.2.0", DesktopUpdates.choose(feed, "40.0.0", previews = false)?.version)
  }

  @Test
  fun previewsComeOnlyWhenWanted() {
    assertEquals("0.0.43", DesktopUpdates.choose(feed, "42.0.0", previews = true)?.version)
    assertNull(DesktopUpdates.choose(feed, "42.0.0", previews = false))
  }

  @Test
  fun aPreviewWaitsForANewerRelease() {
    // Previews turned off on preview 43: release 42 is older, so it stays.
    assertNull(DesktopUpdates.choose(feed, "43.0.0", previews = false))
  }

  @Test
  fun packagesWithoutWhatWasSignedAreLeftOut() {
    val odd = listOf(asset("1.3.0", "50.0.0", "stable").copy(sha256 = "short"), asset("1.4.0", "51.0.0", "stable").copy(packageId = "Other"))
    assertNull(DesktopUpdates.choose(odd, "40.0.0", previews = false))
  }

  @Test
  fun theFeedTheReleaseToolsSignIsRead() {
    val fixture = Json.parseToJsonElement(File(System.getProperty("signedUpdate")).readText()).jsonObject
    val envelope = fixture.getValue("envelope").toString().toByteArray()
    val key = DesktopUpdates.publicKey(fixture.getValue("publicKey").jsonPrimitive.content)
    val feed = DesktopUpdates.verified(envelope, key, "AI Detector Windows updates v1\n")
    val assets = Json { ignoreUnknownKeys = true }.decodeFromString<DesktopUpdates.Feed>(feed!!.decodeToString()).assets
    assertEquals("1.0.1", DesktopUpdates.choose(assets, "1.0.0", previews = false)?.version)
  }

  @Test
  fun onlyAFeedTheReleaseKeySignedForThisSystemIsRead() {
    val pair = KeyPairGenerator.getInstance("Ed25519").generateKeyPair()
    // The 32 bytes of the key, as the release workflow keeps it.
    val raw = Base64.getEncoder().encodeToString(pair.public.encoded.takeLast(32).toByteArray())
    val payload = """{"Assets":[]}""".toByteArray()
    fun envelope(context: String): ByteArray {
      val sign = Signature.getInstance("Ed25519").apply { initSign(pair.private); update(context.toByteArray() + payload) }
      val signature = Base64.getEncoder().encodeToString(sign.sign())
      return """{"payload":"${Base64.getEncoder().encodeToString(payload)}","signature":"$signature"}""".toByteArray()
    }
    val key = DesktopUpdates.publicKey(raw)
    assertContentEquals(payload, DesktopUpdates.verified(envelope("AI Detector Windows updates v1\n"), key, "AI Detector Windows updates v1\n"))
    assertNull(DesktopUpdates.verified(envelope("AI Detector macOS updates v1\n"), key, "AI Detector Windows updates v1\n"))
    val other = DesktopUpdates.publicKey(Base64.getEncoder().encodeToString(
      KeyPairGenerator.getInstance("Ed25519").generateKeyPair().public.encoded.takeLast(32).toByteArray()))
    assertNull(DesktopUpdates.verified(envelope("AI Detector Windows updates v1\n"), other, "AI Detector Windows updates v1\n"))
  }
}
