// The app of a phone, which is in no store: it goes along with the version of its server.
package com.eschouten.aidetector.app

import com.eschouten.aidetector.ui.NewerApp

/** Where the app for Android of this [version] is, among the downloads of that release; none of a build
 *  of one's own. */
fun androidApp(version: String): String? {
  if (!version.first().isDigit()) return null
  // As distribution/release_config.py calls releases, and the previews of a branch.
  val release = if (version.startsWith("0.0.")) "test-$version" else "v$version"
  return "https://github.com/ESchouten/ai-detector/releases/download/$release/AI-Detector-$version-android.apk"
}

/** Gets the app that goes with a server of this [version], so that it only has to be put in place. */
suspend fun NewerApp.follow(version: String) {
  androidApp(version)?.let { fetch(version, it) }
}
