// Alerts that reach a phone wherever it is: how it asks for them, and what it is sent.
package com.eschouten.aidetector.api

import kotlin.time.Instant
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

/** Whether this phone takes alerts. It asks for those of the server with this [key]. */
@Serializable
data class PhoneAlerts(val key: String, val on: Boolean)

/** Where messages to this phone go, and what they are encrypted with for it alone. */
@Serializable
data class Subscription(val endpoint: String, val p256dh: String, val auth: String)

@Serializable
data class PhoneDetectors(val detectors: List<String>)

/** What a message is about: its first line. The bytes after that belong to it. */
@Serializable
sealed interface PhoneMessage

/** An event. Its picture follows, unless this phone has that already. */
@Serializable
@SerialName("alert")
data class PhoneAlert(
  val event: String,
  /** The same for alerts that are about the same, of which only the newest has to be seen. */
  val matter: String,
  val detector: String,
  @SerialName("detector_name") val detectorName: String,
  val title: String,
  val text: String,
  val at: Instant,
  /** It asks for attention, and does not only bring what this phone shows up to date. */
  val rings: Boolean,
  /** Somebody has to go and look at once. */
  val go: Boolean,
) : PhoneMessage

/** A [part] of the clip of an event, counted from 0. */
@Serializable
@SerialName("clip")
data class PhoneClip(val event: String, val part: Int, val parts: Int) : PhoneMessage

/** Something else to tell a person. */
@Serializable
@SerialName("notice")
data class PhoneNotice(val text: String) : PhoneMessage
