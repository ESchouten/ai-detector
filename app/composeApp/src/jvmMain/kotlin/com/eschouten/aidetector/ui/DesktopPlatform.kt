package com.eschouten.aidetector.ui

import com.eschouten.aidetector.api.Api
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.awt.Desktop
import java.awt.FileDialog
import java.awt.Frame
import java.io.File
import java.net.URI
import java.util.Locale

class DesktopPlatform(override val computer: Computer?) : Platform {
  override val place = Place.Computer
  override val deviceLanguage: String = Locale.getDefault().toLanguageTag()

  override fun open(url: String) {
    runCatching { Desktop.getDesktop().browse(URI(url)) }
  }

  override suspend fun download(api: Api, url: String, name: String) {
    val target = withContext(Dispatchers.Main) {
      FileDialog(null as Frame?, name, FileDialog.SAVE).apply { file = name; isVisible = true }
        .let { dialog -> dialog.file?.let { File(dialog.directory, it) } }
    } ?: return
    val bytes = api.bytes(url.substringAfter("/api/v1"))
    withContext(Dispatchers.IO) { target.writeBytes(bytes) }
  }

  override suspend fun pickFile(): Picked? {
    val file = withContext(Dispatchers.Main) {
      FileDialog(null as Frame?, "", FileDialog.LOAD).apply { isVisible = true }
        .let { dialog -> dialog.file?.let { File(dialog.directory, it) } }
    } ?: return null
    return withContext(Dispatchers.IO) { Picked(file.name, file.readBytes()) }
  }
}
