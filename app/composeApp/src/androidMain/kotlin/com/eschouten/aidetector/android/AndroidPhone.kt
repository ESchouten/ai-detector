package com.eschouten.aidetector.android

import android.content.ActivityNotFoundException
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts.CreateDocument
import androidx.activity.result.contract.ActivityResultContracts.OpenDocument
import androidx.core.content.edit
import androidx.core.net.toUri
import com.appstractive.dnssd.DiscoveryEvent
import com.appstractive.dnssd.discoverServices
import com.eschouten.aidetector.api.Api
import com.eschouten.aidetector.api.Problem
import com.eschouten.aidetector.ui.Nearby
import com.eschouten.aidetector.ui.Platform
import com.google.mlkit.vision.barcode.common.Barcode
import com.google.mlkit.vision.codescanner.GmsBarcodeScannerOptions
import com.google.mlkit.vision.codescanner.GmsBarcodeScanning
import io.ktor.utils.io.jvm.javaio.toInputStream
import java.io.File
import java.io.IOException
import java.io.OutputStream
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.mapNotNull
import kotlinx.coroutines.withContext

/** A phone or tablet. It has to be made before the [activity] starts, because of the files that it
 *  asks for. */
class AndroidPhone(private val activity: ComponentActivity) : Platform {
  override val deviceName: String = Build.MODEL
  override val languages get() = activity.resources.configuration.locales.toLanguageTags().split(',')

  private val memory = activity.getSharedPreferences("app", Context.MODE_PRIVATE)
  override fun kept(name: String): String? = memory.getString(name, null)
  override fun keep(name: String, value: String?) = memory.edit { putString(name, value) }

  override fun open(url: String) = try {
    activity.startActivity(Intent(Intent.ACTION_VIEW, url.toUri()))
  } catch (_: ActivityNotFoundException) {
    // Telegram's own link, on a phone without Telegram.
  }

  override fun copy(text: String) =
    activity.getSystemService(ClipboardManager::class.java).setPrimaryClip(ClipData.newPlainText("AI Detector", text))

  // ---- finding the computer ----

  /** With the scanner of Google Play services, which asks nobody for the camera. */
  override val scan: suspend () -> String? = {
    val read = CompletableDeferred<String?>()
    val options = GmsBarcodeScannerOptions.Builder().setBarcodeFormats(Barcode.FORMAT_QR_CODE).enableAutoZoom().build()
    GmsBarcodeScanning.getClient(activity, options).startScan()
      .addOnSuccessListener { read.complete(it.rawValue) }
      .addOnCanceledListener { read.complete(null) }
      .addOnFailureListener { read.completeExceptionally(Problem(Problem.NOT_SCANNED, cause = it)) }
    read.await()
  }

  override val nearby = discoverServices("_http._tcp").mapNotNull { event ->
    if (event is DiscoveryEvent.Discovered && event.service.name.startsWith("AI Detector")) event.resolve()
    (event as? DiscoveryEvent.Resolved)?.service?.run { Nearby(addresses, port) }
  }

  // ---- files, which a person points out ----

  private var chosen = CompletableDeferred<Uri?>()
  private val new = activity.registerForActivityResult(CreateDocument("application/octet-stream")) { chosen.complete(it) }
  private val old = activity.registerForActivityResult(OpenDocument()) { chosen.complete(it) }

  private suspend fun chosen(ask: () -> Unit): Uri? {
    chosen = CompletableDeferred()
    ask()
    return chosen.await()
  }

  override suspend fun save(api: Api, url: String, name: String) {
    val to = chosen { new.launch(name) } ?: return
    write(api, url) { activity.contentResolver.openOutputStream(to) ?: throw IOException("$to is gone") }
  }

  override suspend fun pick(vararg extensions: String): ByteArray? {
    val from = chosen { old.launch(extensions.map { "application/$it" }.toTypedArray()) } ?: return null
    return withContext(Dispatchers.IO) { activity.contentResolver.openInputStream(from)?.use { it.readBytes() } }
  }

  override suspend fun playable(api: Api, url: String): String {
    val file = File(activity.cacheDir, "clip-${url.hashCode()}.mp4")
    if (!file.exists()) {
      activity.cacheDir.listFiles { it.name.startsWith("clip-") }?.forEach(File::delete)
      val part = File(activity.cacheDir, "clip-part")
      write(api, url, part::outputStream)
      part.renameTo(file)
    }
    return file.toUri().toString()
  }

  private suspend fun write(api: Api, url: String, to: () -> OutputStream) = withContext(Dispatchers.IO) {
    api.download(url) { from ->
      try {
        to().use { from.toInputStream().copyTo(it) }
      } catch (failed: IOException) {
        throw Problem(Problem.NOT_SAVED, cause = failed)
      }
    }
  }
}
