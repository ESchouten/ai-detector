package com.eschouten.aidetector.android

import android.content.ActivityNotFoundException
import android.content.Intent
import android.net.Uri
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.net.toUri
import com.eschouten.aidetector.api.Api
import com.eschouten.aidetector.ui.Picked
import com.eschouten.aidetector.ui.Place
import com.eschouten.aidetector.ui.Platform
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale

class AndroidPlatform(private val activity: ComponentActivity) : Platform {
  override val place = Place.Phone
  override val deviceLanguage: String get() = Locale.getDefault().toLanguageTag()

  private var chosen: CompletableDeferred<Uri?>? = null
  private val create = activity.registerForActivityResult(ActivityResultContracts.CreateDocument("*/*")) { chosen?.complete(it) }
  private val open = activity.registerForActivityResult(ActivityResultContracts.OpenDocument()) { chosen?.complete(it) }

  private suspend fun choose(ask: () -> Unit): Uri? = CompletableDeferred<Uri?>().also { chosen = it; ask() }.await()

  override fun open(url: String) {
    try {
      activity.startActivity(Intent(Intent.ACTION_VIEW, url.toUri()))
    } catch (_: ActivityNotFoundException) {
      // Nothing on this phone opens it.
    }
  }

  override suspend fun download(api: Api, url: String, name: String) {
    val target = choose { create.launch(name) } ?: return
    val bytes = api.bytes(url.substringAfter("/api/v1"))
    withContext(Dispatchers.IO) {
      activity.contentResolver.openOutputStream(target)?.use { it.write(bytes) }
    }
  }

  override suspend fun pickFile(): Picked? {
    val file = choose { open.launch(arrayOf("application/zip", "application/json")) } ?: return null
    return withContext(Dispatchers.IO) {
      val bytes = activity.contentResolver.openInputStream(file)?.use { it.readBytes() } ?: return@withContext null
      Picked(file.lastPathSegment?.substringAfterLast('/') ?: "backup", bytes)
    }
  }

  /** The player cannot send the key the server asks of this phone, so it plays a copy. */
  override suspend fun playable(api: Api, url: String): String {
    val bytes = api.bytes(url.substringAfter("/api/v1"))
    return withContext(Dispatchers.IO) {
      val folder = File(activity.cacheDir, "videos").apply { mkdirs() }
      folder.listFiles()?.forEach { it.delete() }
      File(folder, url.substringAfterLast('/')).apply { writeBytes(bytes) }.toUri().toString()
    }
  }
}
