package com.eschouten.aidetector.android

import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageInstaller
import android.content.pm.PackageInstaller.InstallConstraints
import android.content.pm.PackageInstaller.InstallConstraintsResult
import android.content.pm.PackageInstaller.SessionParams
import android.os.Build
import androidx.annotation.RequiresApi
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.core.content.ContextCompat
import androidx.core.content.IntentCompat
import androidx.core.content.pm.PackageInfoCompat.getLongVersionCode
import com.eschouten.aidetector.api.Problem
import com.eschouten.aidetector.ui.NewerApp
import java.io.File
import java.io.IOException
import java.net.URL
import kotlin.time.Duration.Companion.days
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.MainScope
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

private const val ANSWER = "com.eschouten.aidetector.INSTALLED"
private const val MUTABLE = PendingIntent.FLAG_MUTABLE or PendingIntent.FLAG_UPDATE_CURRENT

/** Puts a newer version of this app in place, which Android only does when the makers of this one signed
 *  it too. */
internal class Updater(private val context: Context) : NewerApp {
  private val packages = context.packageManager
  private val installer = packages.packageInstaller
  private val own = packages.getPackageInfo(context.packageName, 0)

  private val fetched get() = context.cacheDir.listFiles { it.name.startsWith("app-") }!!.toList()
  private var newer by mutableStateOf(fetched.find(::isNewer))
  override val ready get() = newer != null

  /** Not all is: a server can also have an older version than this app. */
  private fun isNewer(app: File): Boolean {
    val there = packages.getPackageArchiveInfo(app.path, 0) ?: return false
    return getLongVersionCode(there) > getLongVersionCode(own)
  }

  override suspend fun fetch(version: String, address: String) {
    if (version == own.versionName) return
    val app = File(context.cacheDir, "app-$version.apk")
    if (!app.exists()) try {
      withContext(Dispatchers.IO) { download(address, app) }
    } catch (_: IOException) {
      // It is tried again the next time that the app is opened.
      return
    }
    newer = app.takeIf(::isNewer)
    if (ready && Build.VERSION.SDK_INT >= 34 && hasDoneSoBefore()) askWhenUnused()
  }

  private fun download(address: String, app: File) {
    fetched.forEach(File::delete)
    val part = File(context.cacheDir, "app-part")
    URL(address).openStream().use { from -> part.outputStream().use(from::copyTo) }
    part.renameTo(app)
  }

  /** The first time, Android asks the person whether this app may install one. */
  @RequiresApi(30)
  private fun hasDoneSoBefore() =
    packages.canRequestPackageInstalls() && packages.getInstallSourceInfo(own.packageName).installingPackageName == own.packageName

  /** Has Android tell [UnusedReceiver] once nobody uses the app, such as at night. */
  @RequiresApi(34)
  private fun askWhenUnused() {
    val unused = PendingIntent.getBroadcast(context, 0, Intent(context, UnusedReceiver::class.java), MUTABLE)
    installer.waitForInstallConstraints(listOf(own.packageName), InstallConstraints.GENTLE_UPDATE, unused.intentSender, 7.days.inWholeMilliseconds)
  }

  /** Puts what was fetched in place, without anybody there to answer Android. */
  suspend fun installUnseen() {
    val app = newer ?: return
    commit(handedOver(app))
  }

  override suspend fun install() {
    val last = answers(handedOver(newer!!)).first { answer ->
      val asks = answer.status == PackageInstaller.STATUS_PENDING_USER_ACTION
      if (asks) context.startActivity(IntentCompat.getParcelableExtra(answer, Intent.EXTRA_INTENT, Intent::class.java))
      !asks
    }
    if (last.status != PackageInstaller.STATUS_SUCCESS && last.status != PackageInstaller.STATUS_FAILURE_ABORTED)
      throw Problem(Problem.NOT_UPDATED, cause = IOException(last.getStringExtra(PackageInstaller.EXTRA_STATUS_MESSAGE)))
  }

  private val Intent.status get() = getIntExtra(PackageInstaller.EXTRA_STATUS, PackageInstaller.STATUS_FAILURE)

  /** What Android says while it puts the app of this [session] in place. */
  private fun answers(session: Int) = callbackFlow {
    val receiver = object : BroadcastReceiver() {
      override fun onReceive(context: Context, answer: Intent) {
        // It also answers for what it had before, which is no longer to be put in place.
        if (answer.getIntExtra(PackageInstaller.EXTRA_SESSION_ID, 0) == session) trySend(answer)
      }
    }
    ContextCompat.registerReceiver(context, receiver, IntentFilter(ANSWER), ContextCompat.RECEIVER_NOT_EXPORTED)
    commit(session)
    awaitClose { context.unregisterReceiver(receiver) }
  }

  private fun commit(session: Int) {
    val answer = PendingIntent.getBroadcast(context, 0, Intent(ANSWER).setPackage(context.packageName), MUTABLE)
    installer.openSession(session).use { it.commit(answer.intentSender) }
  }

  /** Gives Android the newer version, instead of what it had of this app before. */
  private suspend fun handedOver(app: File): Int = withContext(Dispatchers.IO) {
    installer.mySessions.forEach { installer.abandonSession(it.sessionId) }
    val how = SessionParams(SessionParams.MODE_FULL_INSTALL)
    how.setAppPackageName(context.packageName)
    if (Build.VERSION.SDK_INT >= 31) how.setRequireUserAction(SessionParams.USER_ACTION_NOT_REQUIRED)
    val id = installer.createSession(how)
    installer.openSession(id).use { session ->
      session.openWrite("app", 0, app.length()).use { to ->
        app.inputStream().use { it.copyTo(to) }
        session.fsync(to)
      }
    }
    id
  }
}

/** Hears from Android that nobody uses the app. */
@RequiresApi(34)
class UnusedReceiver : BroadcastReceiver() {
  override fun onReceive(context: Context, intent: Intent) {
    val result = intent.getParcelableExtra(PackageInstaller.EXTRA_INSTALL_CONSTRAINTS_RESULT, InstallConstraintsResult::class.java)
    // Else it was used all the time that was asked for.
    if (result?.areAllConstraintsSatisfied() != true) return
    val installed = goAsync()
    MainScope().launch {
      Updater(context).installUnseen()
      installed.finish()
    }
  }
}
