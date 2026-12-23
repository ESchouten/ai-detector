@file:OptIn(ExperimentalWasmJsInterop::class)

package com.eschouten.aidetector.browser

import com.eschouten.aidetector.api.Api
import com.eschouten.aidetector.ui.HomeScreen
import com.eschouten.aidetector.ui.Platform
import kotlin.coroutines.resume
import kotlin.js.ExperimentalWasmJsInterop
import kotlin.js.Promise
import kotlinx.browser.document
import kotlinx.browser.window
import kotlinx.coroutines.await
import kotlinx.coroutines.suspendCancellableCoroutine
import org.khronos.webgl.ArrayBuffer
import org.khronos.webgl.Int8Array
import org.khronos.webgl.toByteArray
import org.w3c.dom.HTMLAnchorElement
import org.w3c.dom.HTMLInputElement
import org.w3c.dom.HTMLTextAreaElement
import org.w3c.dom.get
import org.w3c.dom.set
import org.w3c.files.Blob
import org.w3c.files.get

internal object Browser : Platform {
  override val deviceName = nameOf(window.navigator.userAgent)
  override val languages get() = List(window.navigator.languages.length) { window.navigator.languages[it].toString() }

  override fun open(url: String) {
    // What opens another app would leave an empty page behind.
    if (url.startsWith("http")) window.open(url, "_blank", "noopener") else window.location.href = url
  }

  /** The browser itself downloads it, so nothing of it has to be kept here. */
  override suspend fun save(api: Api, url: String, name: String) {
    val link = document.createElement("a") as HTMLAnchorElement
    link.href = url
    link.download = name
    link.click()
  }

  /** The way that also works on a page that did not come over HTTPS, as on a network at home. */
  override fun copy(text: String) {
    val field = document.createElement("textarea") as HTMLTextAreaElement
    field.value = text
    document.body!!.append(field)
    field.select()
    document.execCommand("copy")
    field.remove()
  }

  override fun kept(name: String): String? = window.localStorage[name]
  override fun keep(name: String, value: String?) {
    if (value == null) window.localStorage.removeItem(name) else window.localStorage[name] = value
  }

  /** An iPad says that it is a Mac, but a Mac has no screen to touch. */
  override val homeScreen: HomeScreen?
    get() {
      val agent = window.navigator.userAgent
      return when {
        window.matchMedia("(display-mode: standalone)").matches -> null
        "Android" in agent -> HomeScreen.Android
        "iPhone" in agent || "iPad" in agent || ("Macintosh" in agent && window.navigator.maxTouchPoints > 1) -> HomeScreen.Apple
        else -> null
      }
    }

  override suspend fun pick(vararg extensions: String): ByteArray? {
    val input = document.createElement("input") as HTMLInputElement
    input.type = "file"
    input.accept = extensions.joinToString(",") { ".$it" }
    val file = suspendCancellableCoroutine { picked ->
      input.addEventListener("change", { picked.resume(input.files?.get(0)) })
      input.addEventListener("cancel", { picked.resume(null) })
      input.click()
    }
    return file?.let { Int8Array(bytes(it).await<ArrayBuffer>()).toByteArray() }
  }
}

private fun bytes(file: Blob): Promise<ArrayBuffer> = js("file.arrayBuffer()")

/** iPhone · Safari, by which a person knows it among the devices. */
internal fun nameOf(agent: String): String {
  fun first(vararg names: Pair<String, String>) = names.firstOrNull { (sign) -> sign in agent }?.second
  val device = first(
    "iPhone" to "iPhone", "iPad" to "iPad", "Android" to "Android", "Windows" to "Windows",
    "Macintosh" to "Mac", "CrOS" to "Chromebook", "Linux" to "Linux",
  )
  val browser = first(
    "Edg" to "Edge", "OPR/" to "Opera", "SamsungBrowser" to "Samsung Internet", "FxiOS" to "Firefox", "Firefox" to "Firefox",
    "CriOS" to "Chrome", "Chrome" to "Chrome", "Safari" to "Safari",
  )
  return listOfNotNull(device, browser).joinToString(" · ")
}
