@file:OptIn(ExperimentalComposeUiApi::class, ExperimentalWasmJsInterop::class)

package com.eschouten.aidetector.browser

import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.window.ComposeViewport
import com.eschouten.aidetector.App
import com.eschouten.aidetector.Route
import com.eschouten.aidetector.address
import com.eschouten.aidetector.api.Server
import com.eschouten.aidetector.rememberPages
import com.eschouten.aidetector.routeAt
import com.eschouten.aidetector.wayTo
import com.github.terrakok.navigation3.browser.ChronologicalBrowserNavigation
import kotlin.js.ExperimentalWasmJsInterop
import kotlin.js.toJsString
import kotlinx.browser.window

/** The app in a browser, which comes from the server that it talks to. */
fun main() {
  val code = scannedCode()
  keepWay()
  ComposeViewport(configure = { enableBrowserWindowInsets = true }) {
    val pages = rememberPages()
    // The browser's own back and forward go between the pages, and a reload stays on the same one.
    ChronologicalBrowserNavigation(pages.open, Route::fragment) { routeAt(it.removePrefix("#")) }
    App(Browser, Server(window.location.origin), pages, code)
  }
}

private fun Route.fragment() = "#" + address()

/** The code in the link that somebody scanned, which does not stay in the history. */
private fun scannedCode(): String {
  val code = window.location.hash.substringAfter("#connect=", "")
  if (code.isNotEmpty()) window.history.replaceState(null, "", window.location.pathname)
  return code
}

/** Notes how one comes to the page of an address that somebody typed, as the history has it for
 *  the pages that they went to. */
private fun keepWay() {
  val route = routeAt(window.location.hash.removePrefix("#")) ?: return
  if (window.history.state == null) {
    window.history.replaceState(wayTo(route).joinToString("\n", transform = Route::fragment).toJsString(), "", window.location.href)
  }
}
