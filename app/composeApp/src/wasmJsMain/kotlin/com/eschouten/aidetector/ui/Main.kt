package com.eschouten.aidetector.ui

import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.window.ComposeViewport
import com.eschouten.aidetector.api.Api
import com.eschouten.aidetector.api.ServerAddress
import kotlinx.browser.document
import kotlinx.browser.window
import kotlinx.coroutines.suspendCancellableCoroutine
import org.khronos.webgl.ArrayBuffer
import org.khronos.webgl.Int8Array
import org.khronos.webgl.get
import org.w3c.dom.HTMLAnchorElement
import org.w3c.dom.HTMLInputElement
import org.w3c.files.FileReader
import org.w3c.files.get
import kotlin.coroutines.resume

/** The app in a browser, served by the server it talks to; the page's cookie says who it is. */
@OptIn(ExperimentalComposeUiApi::class)
fun main() {
  ComposeViewport(document.body!!) {
    App(BrowserPlatform, ServerAddress(window.location.origin))
  }
}

@OptIn(kotlin.js.ExperimentalWasmJsInterop::class)
private object BrowserPlatform : Platform {
  override val place = Place.Browser
  override val deviceLanguage: String get() = window.navigator.language

  override fun open(url: String) {
    window.open(url, "_blank", "noopener")
  }

  /** The browser downloads it itself, with the page's cookie, without holding it in memory here. */
  override suspend fun download(api: Api, url: String, name: String) {
    val anchor = document.createElement("a") as HTMLAnchorElement
    anchor.href = url
    anchor.download = name
    anchor.click()
  }

  override suspend fun pickFile(): Picked? = suspendCancellableCoroutine { done ->
    val input = document.createElement("input") as HTMLInputElement
    input.type = "file"
    input.accept = ".zip,.json"
    input.onchange = {
      val file = input.files?.get(0)
      if (file == null) done.resume(null)
      else {
        val reader = FileReader()
        reader.onload = {
          val buffer = Int8Array(reader.result as ArrayBuffer)
          done.resume(Picked(file.name, ByteArray(buffer.length) { buffer[it] }))
        }
        reader.onerror = { done.resume(null) }
        reader.readAsArrayBuffer(file)
      }
    }
    input.click()
  }
}
