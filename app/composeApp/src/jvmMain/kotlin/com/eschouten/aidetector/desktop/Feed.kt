package com.eschouten.aidetector.desktop

import com.eschouten.aidetector.api.json
import java.lang.module.ModuleDescriptor.Version
import java.security.GeneralSecurityException
import java.security.KeyFactory
import java.security.PublicKey
import java.security.Signature
import java.security.spec.X509EncodedKeySpec
import kotlin.io.encoding.Base64
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

/** A package among the updates. The names are Velopack's, and the last two are of a release of AI
 *  Detector (distribution/updates.py). */
@Serializable
data class Offered(
  @SerialName("PackageId") val id: String,
  @SerialName("Version") val version: String,
  @SerialName("Type") val type: String,
  @SerialName("FileName") val url: String,
  @SerialName("SHA256") val sha256: String,
  @SerialName("Size") val size: Long,
  @SerialName("BuildVersion") val build: String,
  @SerialName("ReleaseChannel") val channel: String,
)

/** The newest package that was made after the [build] that is installed. Releases and previews
 *  have one numbering, so nothing older ever takes the place of something newer. */
fun List<Offered>.newerThan(build: String, previews: Boolean): Offered? =
  filter { it.id == "AIDetector" && it.type == "Full" && (it.channel == "stable" || previews && it.channel == "preview") }
    .maxByOrNull { Version.parse(it.build) }
    ?.takeIf { Version.parse(it.build) > Version.parse(build) }

/** The list of packages with its signature, as a release publishes it. */
@Serializable
private data class Envelope(val payload: String, val signature: String)

@Serializable
private data class Feed(@SerialName("Assets") val offered: List<Offered>)

/** What a list of updates offers, when the release [key] signed it for this system, which is the
 *  [purpose] (distribution/release_signatures.py); none when it did not. */
fun offered(envelope: String, key: String, purpose: String): List<Offered>? = try {
  val signed = json.decodeFromString<Envelope>(envelope)
  val payload = Base64.decode(signed.payload)
  val check = Signature.getInstance("Ed25519").apply {
    initVerify(publicKey(key))
    update(purpose.toByteArray())
    update(payload)
  }
  if (check.verify(Base64.decode(signed.signature))) json.decodeFromString<Feed>(payload.decodeToString()).offered else null
} catch (_: IllegalArgumentException) {
  null
} catch (_: GeneralSecurityException) {
  null
}

/** The key is the 32 bytes of Ed25519, which Java wants with what stands before them in X.509. */
private fun publicKey(base64: String): PublicKey {
  val x509 = "302a300506032b6570032100".hexToByteArray() + Base64.decode(base64)
  return KeyFactory.getInstance("Ed25519").generatePublic(X509EncodedKeySpec(x509))
}
