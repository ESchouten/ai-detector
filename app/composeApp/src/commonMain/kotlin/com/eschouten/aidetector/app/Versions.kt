// The app of a phone, which is in no store: it goes along with the version of its server.
package com.eschouten.aidetector.app

import com.eschouten.aidetector.ui.NewerApp

/** Where the app for Android of this [version] is, among the downloads of that release; none of a build
 *  of one's own. Previews have none either, until there is a key to sign it with. */
fun androidApp(version: String): String? {
  if (!version.first().isDigit() || version.startsWith("0.0.")) return null
  return "https://github.com/ESchouten/ai-detector/releases/download/v$version/AI-Detector-$version-android.apk"
}

/** Gets the app that goes with a server of this [version], so that it only has to be put in place. */
suspend fun NewerApp.follow(version: String) {
  androidApp(version)?.let { fetch(version, it) }
}
