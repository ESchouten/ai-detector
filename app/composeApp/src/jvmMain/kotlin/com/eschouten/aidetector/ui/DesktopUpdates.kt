package com.eschouten.aidetector.ui

import com.eschouten.aidetector.ui.Installation.Os
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.io.File
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.security.KeyFactory
import java.security.MessageDigest
import java.security.PublicKey
import java.security.Signature
import java.security.spec.X509EncodedKeySpec
import java.util.Base64

/**
 * Updates of the app on Windows and macOS, from the release's signed feed (release_signatures.py):
 * only what AI Detector's release key signed is installed. The feed lists the releases and
 * previews; a preview is chosen only when the person wants previews. The full package is
 * downloaded, checked against the signed size and SHA-256, and handed to Velopack, which puts
 * it in place once this app has quit and starts it again.
 */
class DesktopUpdates(
  private val release: Installation.Release,
  private val velopack: Installation.Velopack,
  private val preferences: Preferences,
  private val scope: CoroutineScope,
  /** Stops what must stop before the files are replaced: the server. */
  private val beforeQuit: () -> Unit,
) : Updates {
  override val version: String = velopack.version

  private val _state = MutableStateFlow<UpdateState>(UpdateState.Unchecked)
  override val state: StateFlow<UpdateState> = _state
  override val includePreviews: StateFlow<Boolean> = preferences.includePreviews

  private var found: Asset? = null

  override fun includePreviews(on: Boolean) {
    preferences.includePreviews(on)
    check()
  }

  override fun check() {
    scope.launch(Dispatchers.IO) {
      _state.value = UpdateState.Checking
      _state.value = runCatching { look() }.getOrElse { UpdateState.Failed(UpdateFailure.Unreachable) }
    }
  }

  private fun look(): UpdateState {
    val envelope = get("${release.feed.trimEnd('/')}/releases.${CHANNEL}.json") ?: return UpdateState.Failed(UpdateFailure.Unreachable)
    val feed = verified(envelope, publicKey(release.key), CONTEXT) ?: return UpdateState.Failed(UpdateFailure.NotGenuine)
    val assets = runCatching { json.decodeFromString<Feed>(feed.decodeToString()).assets }.getOrNull()
      ?: return UpdateState.Failed(UpdateFailure.NotGenuine)
    val chosen = choose(assets, release.build, includePreviews.value)
    found = chosen
    return when {
      chosen != null -> UpdateState.Available(chosen.version)
      release.channel == "preview" && !includePreviews.value -> UpdateState.WaitingForRelease
      else -> UpdateState.UpToDate
    }
  }

  override fun install() {
    val asset = found ?: return
    scope.launch(Dispatchers.IO) {
      val work = File(System.getProperty("java.io.tmpdir"), "ai-detector-update").apply { deleteRecursively(); mkdirs() }
      val pkg = File(work, asset.fileName.substringAfterLast('/'))
      _state.value = UpdateState.Downloading(asset.version, null)
      if (!download(asset, pkg)) return@launch run { _state.value = UpdateState.Failed(UpdateFailure.Unreachable) }
      if (pkg.length() != asset.size || !sha256(pkg).equals(asset.sha256, ignoreCase = true)) {
        pkg.delete()
        return@launch run { _state.value = UpdateState.Failed(UpdateFailure.NotGenuine) }
      }
      beforeQuit()
      val started = runCatching {
        ProcessBuilder(velopack.updater.path, "apply", "--waitPid", "${ProcessHandle.current().pid()}", "--package", pkg.path)
          .redirectErrorStream(true).redirectOutput(ProcessBuilder.Redirect.appendTo(File(Installation.data, "logs/desktop-update.log")))
          .start()
      }.isSuccess
      if (started) kotlin.system.exitProcess(0)
      _state.value = UpdateState.Failed(UpdateFailure.NotApplied)
    }
  }

  private fun download(asset: Asset, to: File): Boolean = runCatching {
    val response = http.send(request(asset.fileName), HttpResponse.BodyHandlers.ofInputStream())
    if (response.statusCode() != 200) return false
    response.body().use { input ->
      to.outputStream().use { output ->
        val buffer = ByteArray(1 shl 16)
        var done = 0L
        while (true) {
          val n = input.read(buffer)
          if (n < 0) break
          output.write(buffer, 0, n)
          done += n
          _state.value = UpdateState.Downloading(asset.version, (done.toFloat() / asset.size).coerceAtMost(1f))
        }
      }
    }
    true
  }.getOrDefault(false)

  private fun get(url: String): ByteArray? = runCatching {
    http.send(request(url), HttpResponse.BodyHandlers.ofByteArray()).takeIf { it.statusCode() == 200 }?.body()
  }.getOrNull()

  private fun request(url: String) = HttpRequest.newBuilder(URI(url)).header("User-Agent", "AI Detector").build()

  /** What the person chose about updates, kept in the data folder beside the settings. */
  class Preferences(private val file: File, previewInstalled: Boolean) {
    @Serializable
    private data class Saved(@SerialName("include_previews") val includePreviews: Boolean)

    private val _includePreviews = MutableStateFlow(
      runCatching { json.decodeFromString<Saved>(file.readText()).includePreviews }.getOrDefault(previewInstalled))
    val includePreviews: StateFlow<Boolean> = _includePreviews

    fun includePreviews(on: Boolean) {
      _includePreviews.value = on
      runCatching { file.parentFile.mkdirs(); file.writeText(json.encodeToString(Saved.serializer(), Saved(on))) }
    }
  }

  @Serializable
  internal data class Envelope(val payload: String, val signature: String)

  @Serializable
  internal data class Feed(@SerialName("Assets") val assets: List<Asset> = emptyList())

  @Serializable
  internal data class Asset(
    @SerialName("PackageId") val packageId: String,
    @SerialName("Version") val version: String,
    @SerialName("Type") val type: String,
    @SerialName("FileName") val fileName: String,
    @SerialName("SHA256") val sha256: String,
    @SerialName("Size") val size: Long,
    @SerialName("BuildVersion") val build: String,
    @SerialName("ReleaseChannel") val channel: String,
  )

  internal companion object {
    private val json = Json { ignoreUnknownKeys = true }
    private val http by lazy { HttpClient.newBuilder().followRedirects(HttpClient.Redirect.NORMAL).build() }

    /** Velopack's name for this system, in the feed's file name. */
    val CHANNEL = if (Installation.os == Os.Mac) "osx" else "win"

    /** What the release signs before the feed (release_signatures.py): a feed for one system is not one for another. */
    val CONTEXT = if (Installation.os == Os.Mac) "AI Detector macOS updates v1\n" else "AI Detector Windows updates v1\n"

    /** The newest full package of a release (and of a preview with [previews]) built after
     *  [installedBuild]; build versions count across both. */
    fun choose(assets: List<Asset>, installedBuild: String, previews: Boolean): Asset? =
      assets.filter { it.type == "Full" && it.packageId == "AIDetector" && it.size > 0 && SHA256.matches(it.sha256) }
        .filter { it.channel == "stable" || (previews && it.channel == "preview") }
        .maxWithOrNull { a, b -> compare(a.build, b.build) }
        ?.takeIf { compare(it.build, installedBuild) > 0 }

    /** The feed in a signed [envelope] ({"payload", "signature"}), when [key] signed it with [context]. */
    fun verified(envelope: ByteArray, key: PublicKey, context: String): ByteArray? = runCatching {
      val signed = json.decodeFromString<Envelope>(envelope.decodeToString())
      val payload = Base64.getDecoder().decode(signed.payload)
      val check = Signature.getInstance("Ed25519")
      check.initVerify(key)
      check.update(context.toByteArray() + payload)
      payload.takeIf { check.verify(Base64.getDecoder().decode(signed.signature)) }
    }.getOrNull()

    /** The release key, as the release workflow's SPARKLE_PUBLIC_KEY: 32 bytes in Base64. */
    fun publicKey(base64: String): PublicKey = KeyFactory.getInstance("Ed25519")
      .generatePublic(X509EncodedKeySpec(ED25519_PREFIX + Base64.getDecoder().decode(base64)))

    private val ED25519_PREFIX = byteArrayOf(0x30, 0x2a, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x03, 0x21, 0x00)
    private val SHA256 = Regex("[0-9a-fA-F]{64}")

    private fun compare(a: String, b: String): Int {
      val x = a.split('.').map { it.toIntOrNull() ?: 0 }
      val y = b.split('.').map { it.toIntOrNull() ?: 0 }
      for (i in 0 until maxOf(x.size, y.size)) {
        val c = x.getOrElse(i) { 0 }.compareTo(y.getOrElse(i) { 0 })
        if (c != 0) return c
      }
      return 0
    }

    private fun sha256(file: File): String {
      val digest = MessageDigest.getInstance("SHA-256")
      file.forEachBlock { block, n -> digest.update(block, 0, n) }
      return digest.digest().joinToString("") { "%02x".format(it) }
    }
  }
}
