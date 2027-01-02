@file:OptIn(BetaInteropApi::class, ExperimentalForeignApi::class)

package com.eschouten.aidetector.ios

import androidx.compose.ui.window.ComposeUIViewController
import com.appstractive.dnssd.DiscoveryEvent
import com.appstractive.dnssd.discoverServices
import com.eschouten.aidetector.PhoneApp
import com.eschouten.aidetector.api.Api
import com.eschouten.aidetector.api.Problem
import com.eschouten.aidetector.ui.Nearby
import com.eschouten.aidetector.ui.Platform
import io.ktor.utils.io.readRemaining
import kotlinx.cinterop.BetaInteropApi
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.readBytes
import kotlinx.cinterop.usePinned
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.IO
import kotlinx.coroutines.flow.mapNotNull
import kotlinx.coroutines.withContext
import kotlinx.io.readByteArray
import platform.Foundation.NSData
import platform.Foundation.NSFileManager
import platform.Foundation.NSLocale
import platform.Foundation.NSTemporaryDirectory
import platform.Foundation.NSURL
import platform.Foundation.NSUserDefaults
import platform.Foundation.create
import platform.Foundation.dataWithContentsOfURL
import platform.Foundation.preferredLanguages
import platform.Foundation.writeToURL
import platform.UIKit.UIActivityViewController
import platform.UIKit.UIApplication
import platform.UIKit.UIDevice
import platform.UIKit.UIDocumentPickerDelegateProtocol
import platform.UIKit.UIDocumentPickerViewController
import platform.UIKit.UIPasteboard
import platform.UIKit.UIViewController
import platform.UIKit.popoverPresentationController
import platform.UniformTypeIdentifiers.UTType
import platform.darwin.NSObject

/** The app of an iPhone or iPad, which iosApp puts in its window. */
@Suppress("unused")
fun mainViewController(): UIViewController {
  lateinit var shown: UIViewController
  val phone = ApplePhone { shown }
  shown = ComposeUIViewController { PhoneApp(phone) }
  return shown
}

private class ApplePhone(private val shown: () -> UIViewController) : Platform {
  override val deviceName = UIDevice.currentDevice.name
  override val languages get() = NSLocale.preferredLanguages.map { it.toString() }

  private val memory = NSUserDefaults.standardUserDefaults
  override fun kept(name: String): String? = memory.stringForKey(name)
  override fun keep(name: String, value: String?) = memory.setObject(value, name)

  override fun open(url: String) {
    NSURL.URLWithString(url)?.let { UIApplication.sharedApplication.openURL(it, emptyMap<Any?, Any>(), null) }
  }

  override fun copy(text: String) {
    UIPasteboard.generalPasteboard.string = text
  }

  override val nearby = discoverServices("_http._tcp").mapNotNull { event ->
    if (event is DiscoveryEvent.Discovered && event.service.name.startsWith("AI Detector")) event.resolve()
    // The name of the connection can stand behind it: 192.168.1.20%en0
    (event as? DiscoveryEvent.Resolved)?.service?.run { Nearby(addresses.map { it.substringBefore('%') }, port) }
  }

  /** The person says in the usual sheet where the file goes. */
  override suspend fun save(api: Api, url: String, name: String) {
    val sheet = UIActivityViewController(listOf(fetched(api, url, name)), null)
    // On an iPad it has to stand somewhere.
    sheet.popoverPresentationController?.sourceView = shown().view
    shown().presentViewController(sheet, true, null)
  }

  override suspend fun pick(vararg extensions: String): ByteArray? {
    val picked = CompletableDeferred<NSURL?>()
    val answer = object : NSObject(), UIDocumentPickerDelegateProtocol {
      override fun documentPicker(controller: UIDocumentPickerViewController, didPickDocumentsAtURLs: List<*>) {
        picked.complete(didPickDocumentsAtURLs.firstOrNull() as NSURL?)
      }

      override fun documentPickerWasCancelled(controller: UIDocumentPickerViewController) {
        picked.complete(null)
      }
    }
    val picker = UIDocumentPickerViewController(forOpeningContentTypes = extensions.mapNotNull { UTType.typeWithFilenameExtension(it) }, asCopy = true)
    // It does not hold on to who hears the answer, which waiting for it here does.
    picker.delegate = answer
    shown().presentViewController(picker, true, null)
    return picked.await()?.let { NSData.dataWithContentsOfURL(it) }?.let { it.bytes?.readBytes(it.length.toInt()) }
  }

  override suspend fun playable(api: Api, url: String): String = fetched(api, url, "clip.mp4").absoluteString!!

  /** A copy of a file of the server, which stays until the next one. */
  private suspend fun fetched(api: Api, url: String, name: String): NSURL = withContext(Dispatchers.IO) {
    val folder = NSURL.fileURLWithPath(NSTemporaryDirectory() + "fetched", isDirectory = true)
    val file = folder.URLByAppendingPathComponent(name)!!
    NSFileManager.defaultManager.removeItemAtURL(folder, null)
    NSFileManager.defaultManager.createDirectoryAtURL(folder, true, null, null)
    api.download(url) { from ->
      val bytes = from.readRemaining().readByteArray()
      val data = bytes.usePinned { NSData.create(bytes = if (bytes.isEmpty()) null else it.addressOf(0), length = bytes.size.toULong()) }
      if (!data.writeToURL(file, true)) throw Problem(Problem.NOT_SAVED)
    }
    file
  }
}
