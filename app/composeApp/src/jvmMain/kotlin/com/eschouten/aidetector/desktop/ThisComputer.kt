package com.eschouten.aidetector.desktop

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import com.eschouten.aidetector.api.Api
import com.eschouten.aidetector.api.Problem
import com.eschouten.aidetector.api.json
import com.eschouten.aidetector.ui.Computer
import com.eschouten.aidetector.ui.Platform
import com.eschouten.aidetector.ui.Updates
import io.ktor.utils.io.jvm.javaio.toInputStream
import java.awt.Desktop
import java.awt.FileDialog
import java.awt.Frame
import java.awt.Toolkit
import java.awt.datatransfer.StringSelection
import java.io.File
import java.io.IOException
import java.net.InetAddress
import java.net.URI
import java.util.Locale
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/** The computer that the app and its server are on. */
class ThisComputer(scope: CoroutineScope) : Platform, Computer {
  override val deviceName: String = InetAddress.getLocalHost().hostName
  override val languages = listOf(Locale.getDefault().toLanguageTag())
  override val computer get() = this

  // ---- what is kept ----

  private val file = File(Installation.data, "desktop.json")
  private val all: MutableMap<String, String> =
    runCatching { json.decodeFromString<MutableMap<String, String>>(file.readText()) }.getOrElse { mutableMapOf() }

  override fun kept(name: String) = all[name]

  override fun keep(name: String, value: String?) {
    if (value == null) all -= name else all[name] = value
    file.writeText(json.encodeToString(all))
  }

  // ---- files, pages and the clipboard ----

  override fun open(url: String) = Desktop.getDesktop().browse(URI(url))

  override fun copy(text: String) = Toolkit.getDefaultToolkit().systemClipboard.setContents(StringSelection(text), null)

  override suspend fun save(api: Api, url: String, name: String) {
    val to = asked(FileDialog.SAVE) { file = name } ?: return
    withContext(Dispatchers.IO) {
      api.download(url) { from ->
        try {
          to.outputStream().use { from.toInputStream().copyTo(it) }
        } catch (failed: IOException) {
          throw Problem(Problem.NOT_SAVED, cause = failed)
        }
      }
    }
  }

  override suspend fun pick(vararg extensions: String): ByteArray? {
    val from = asked(FileDialog.LOAD) {
      // Windows only knows the first of these, and the others only the second.
      file = extensions.joinToString(";") { "*.$it" }
      setFilenameFilter { _, name -> name.substringAfterLast('.').lowercase() in extensions }
    }
    return from?.let { withContext(Dispatchers.IO) { it.readBytes() } }
  }

  private suspend fun asked(what: Int, set: FileDialog.() -> Unit): File? = withContext(Dispatchers.Main) {
    val dialog = FileDialog(null as Frame?, "AI Detector", what).apply(set)
    dialog.isVisible = true
    dialog.files.firstOrNull()
  }

  // ---- the app on this computer ----

  override var opensAtSignIn by mutableStateOf(SignIn.isOn)
    private set

  override fun openAtSignIn(on: Boolean) {
    SignIn.set(on)
    opensAtSignIn = SignIn.isOn
  }

  /** New versions, where the updates of the system do not bring them. */
  val updater: Updater? = Installation.release?.let { release ->
    Installation.velopack?.let { Updater(release, it, this, scope) }
  }

  override val updates: Updates? = updater ?: NoUpdates.takeIf { Installation.os != Os.Linux || Installation.program == null }
}
