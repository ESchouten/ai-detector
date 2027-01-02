package com.eschouten.aidetector.api

import kotlinx.serialization.json.JsonPrimitive

/** Something a person can do something about. `texts/Problems.kt` puts its code into words. */
class Problem(val code: String, val params: Map<String, JsonPrimitive> = emptyMap(), cause: Throwable? = null) :
  Exception(code, cause) {
  constructor(trouble: Trouble) : this(trouble.code, trouble.params)

  companion object {
    /** The server does not answer. */
    const val NO_CONNECTION = "no_connection"

    /** Something went wrong that nobody foresaw. */
    const val FAULT = "fault"

    /** A file could not be written where a person wanted it. */
    const val NOT_SAVED = "not_saved"

    /** This device cannot scan a code, or not yet. */
    const val NOT_SCANNED = "not_scanned"

    /** The phone did not take the newer version of this app. */
    const val NOT_UPDATED = "not_updated"

    /** The phone does not let this app show alerts. */
    const val ALERTS_NOT_ALLOWED = "alerts_not_allowed"

    /** Nothing brings messages to this phone. */
    const val NO_PUSH = "no_push"

    /** This device may not see anything before it is paired. */
    const val PAIR_FIRST = "pair_first"

    /** A camera wants a login, or another one. */
    const val CAMERA_LOGIN_REFUSED = "camera_login_refused"

    /** The picture that a camera showed is too old to save it with. */
    const val CAMERA_CHECK_AGAIN = "camera_check_again"

    const val RECORDING_GONE = "recording_gone"
    const val SETTINGS_DAMAGED = "settings_damaged"
    const val SETTINGS_MISSING = "settings_missing"
  }
}
