package com.eschouten.aidetector.ui

import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.window.ComposeUIViewController
import com.eschouten.aidetector.api.ServerAddress
import platform.Foundation.NSUserDefaults
import platform.UIKit.UIViewController

/** The app on an iPhone or iPad (iosApp): paired with one detector, whose address and key it keeps. */
@Suppress("FunctionName", "unused")
fun MainViewController(): UIViewController {
  lateinit var controller: UIViewController
  val platform = IosPlatform { controller }
  controller = ComposeUIViewController {
    var address by remember { mutableStateOf(savedAddress()) }
    Box(Modifier.safeDrawingPadding()) {
      App(platform, address) { paired ->
        save(paired)
        address = paired
      }
    }
  }
  return controller
}

private val defaults get() = NSUserDefaults.standardUserDefaults

private fun savedAddress(): ServerAddress? =
  defaults.stringForKey("server.url")?.let { ServerAddress(it, defaults.stringForKey("server.key")) }

private fun save(address: ServerAddress?) {
  if (address == null) {
    defaults.removeObjectForKey("server.url")
    defaults.removeObjectForKey("server.key")
  } else {
    defaults.setObject(address.url, "server.url")
    defaults.setObject(address.key, "server.key")
  }
}
