package com.eschouten.aidetector.ui

import com.eschouten.aidetector.api.Api
import kotlinx.cinterop.BetaInteropApi
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.usePinned
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import platform.Foundation.NSData
import platform.Foundation.NSFileManager
import platform.Foundation.NSLocale
import platform.Foundation.NSTemporaryDirectory
import platform.Foundation.NSURL
import platform.Foundation.create
import platform.Foundation.currentLocale
import platform.Foundation.dataWithContentsOfURL
import platform.Foundation.languageIdentifier
import platform.Foundation.writeToURL
import platform.UIKit.UIActivityViewController
import platform.UIKit.UIApplication
import platform.UIKit.UIDocumentPickerDelegateProtocol
import platform.UIKit.UIDocumentPickerViewController
import platform.UIKit.UIViewController
import platform.UniformTypeIdentifiers.UTTypeJSON
import platform.UniformTypeIdentifiers.UTTypeZIP
import platform.darwin.NSObject
import platform.posix.memcpy

/** [controller] presents what the app asks of iOS: sharing a file, picking one. */
@OptIn(ExperimentalForeignApi::class, BetaInteropApi::class)
class IosPlatform(private val controller: () -> UIViewController) : Platform {
  override val place = Place.Phone

  /** The document picker holds its delegate weakly: kept here while it is open. */
  private var picking: NSObject? = null
  override val deviceLanguage: String get() = NSLocale.currentLocale.languageIdentifier.replace('_', '-')

  override fun open(url: String) {
    NSURL.URLWithString(url)?.let { UIApplication.sharedApplication.openURL(it, emptyMap<Any?, Any>(), null) }
  }

  /** The share sheet, where the person saves it to Files or sends it on. */
  override suspend fun download(api: Api, url: String, name: String) {
    val file = copy(api, url, name)
    controller().presentViewController(UIActivityViewController(listOf(file), null), true, null)
  }

  override suspend fun pickFile(): Picked? {
    val chosen = CompletableDeferred<NSURL?>()
    val delegate = object : NSObject(), UIDocumentPickerDelegateProtocol {
      override fun documentPicker(controller: UIDocumentPickerViewController, didPickDocumentsAtURLs: List<*>) {
        chosen.complete(didPickDocumentsAtURLs.firstOrNull() as? NSURL)
      }

      override fun documentPickerWasCancelled(controller: UIDocumentPickerViewController) {
        chosen.complete(null)
      }
    }
    val picker = UIDocumentPickerViewController(forOpeningContentTypes = listOf(UTTypeZIP, UTTypeJSON), asCopy = true)
    picker.delegate = delegate
    picking = delegate
    controller().presentViewController(picker, true, null)
    val url = chosen.await().also { picking = null } ?: return null
    return withContext(Dispatchers.Default) {
      val data = NSData.dataWithContentsOfURL(url) ?: return@withContext null
      Picked(url.lastPathComponent ?: "backup", data.toByteArray())
    }
  }

  /** The player cannot send the key the server asks of this phone, so it plays a copy. */
  override suspend fun playable(api: Api, url: String): String =
    copy(api, url, url.substringAfterLast('/')).absoluteString ?: url

  private suspend fun copy(api: Api, url: String, name: String): NSURL {
    val bytes = api.bytes(url.substringAfter("/api/v1"))
    return withContext(Dispatchers.Default) {
      val folder = NSURL.fileURLWithPath(NSTemporaryDirectory() + "files", isDirectory = true)
      NSFileManager.defaultManager.removeItemAtURL(folder, null)
      NSFileManager.defaultManager.createDirectoryAtURL(folder, true, null, null)
      val file = folder.URLByAppendingPathComponent(name)!!
      bytes.toData().writeToURL(file, true)
      file
    }
  }
}

@OptIn(ExperimentalForeignApi::class)
private fun NSData.toByteArray(): ByteArray = ByteArray(length.toInt()).apply {
  if (isNotEmpty()) usePinned { memcpy(it.addressOf(0), this@toByteArray.bytes, this@toByteArray.length) }
}

@OptIn(ExperimentalForeignApi::class, BetaInteropApi::class)
private fun ByteArray.toData(): NSData = usePinned { NSData.create(bytes = it.addressOf(0), length = size.toULong()) }
