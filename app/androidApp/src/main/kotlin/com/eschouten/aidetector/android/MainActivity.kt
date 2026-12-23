package com.eschouten.aidetector.android

import android.content.SharedPreferences
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.core.content.edit
import com.eschouten.aidetector.api.ServerAddress
import com.eschouten.aidetector.ui.App

/** The app on a phone: paired with one detector, whose address and key it keeps. */
class MainActivity : ComponentActivity() {
  private lateinit var platform: AndroidPlatform

  override fun onCreate(savedInstanceState: Bundle?) {
    enableEdgeToEdge()
    super.onCreate(savedInstanceState)
    // Before the activity starts: it asks for files through results registered here.
    platform = AndroidPlatform(this)
    val saved = getSharedPreferences("server", MODE_PRIVATE)
    setContent {
      var address by remember { mutableStateOf(saved.address()) }
      Box(Modifier.safeDrawingPadding()) {
        App(platform, address) { paired ->
          saved.save(paired)
          address = paired
        }
      }
    }
  }
}

private fun SharedPreferences.address(): ServerAddress? =
  getString("url", null)?.let { ServerAddress(it, getString("key", null)) }

private fun SharedPreferences.save(address: ServerAddress?) = edit {
  clear()
  if (address != null) putString("url", address.url).putString("key", address.key)
}
