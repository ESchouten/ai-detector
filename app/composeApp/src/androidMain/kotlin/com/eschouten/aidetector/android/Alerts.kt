// The alerts of this phone, which come in while the app is closed too.
package com.eschouten.aidetector.android

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.media.MediaMetadataRetriever
import android.os.Build
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import com.eschouten.aidetector.api.PhoneAlert
import com.eschouten.aidetector.api.PhoneClip
import com.eschouten.aidetector.api.PhoneNotice
import com.eschouten.aidetector.api.Problem
import com.eschouten.aidetector.api.Subscription
import com.eschouten.aidetector.app.Inbox
import com.eschouten.aidetector.app.Push
import com.eschouten.aidetector.app.ask
import com.eschouten.aidetector.app.language
import com.eschouten.aidetector.app.moved
import com.eschouten.aidetector.texts.speak
import java.io.ByteArrayOutputStream
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.MainScope
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull
import kotlinx.io.files.Path
import org.unifiedpush.android.connector.FailedReason
import org.unifiedpush.android.connector.PushService
import org.unifiedpush.android.connector.UnifiedPush
import org.unifiedpush.android.connector.data.PushEndpoint
import org.unifiedpush.android.connector.data.PushMessage

/** What gets the alerts and what shows them share this. All of it is on the main thread. */
internal class Alerts private constructor(private val context: Context) : Push {
  private val memory = PhoneMemory(context)
  private val notifications = Notifications(context)
  private val scope = MainScope()

  // Android shows such pictures from 12 on. Before that they are made of the clip.
  override val inbox = Inbox(Path(context.filesDir.path, "alerts"), if (Build.VERSION.SDK_INT >= 31) null else ::still)

  private var shown by mutableStateOf<String?>(null)
  override var opened: String?
    get() = shown
    set(event) {
      shown = event
      alert(event)?.let { notifications.remove(it.matter) }
    }

  private fun alert(event: String?) = inbox.all.find { it.alert.event == event }?.alert

  override suspend fun allowed() = notifications.allowed

  // ---- where they come from ----

  private var asked: CompletableDeferred<Subscription>? = null

  /** By way of Google, or on a phone without its services of an app such as ntfy. */
  override suspend fun subscribe(key: String): Subscription {
    val services = UnifiedPush.getDistributors(context)
    val service = context.packageName.takeIf(services::contains) ?: services.firstOrNull() ?: throw Problem(Problem.NO_PUSH)
    val answer = CompletableDeferred<Subscription>()
    asked = answer
    UnifiedPush.saveDistributor(context, service)
    UnifiedPush.register(context, instance = key, vapid = key)
    return withTimeoutOrNull(30.seconds) { answer.await() } ?: throw Problem(Problem.NO_PUSH)
  }

  override fun unsubscribe() = UnifiedPush.removeDistributor(context)

  fun reachedAt(here: Subscription) {
    if (asked?.complete(here) != true) scope.launch { memory.moved(here) }
  }

  fun notReached(why: FailedReason) {
    asked?.completeExceptionally(Problem(Problem.NO_PUSH, cause = IllegalStateException(why.name)))
  }

  // ---- what they bring ----

  fun take(message: ByteArray) {
    when (val about = inbox.take(message)) {
      is PhoneAlert -> show(about, about.rings)
      // The picture can be there only now.
      is PhoneClip -> if (inbox.all.any { it.alert.event == about.event && it.clip != null }) show(alert(about.event)!!, rings = false)
      is PhoneNotice -> notifications.show(about)
      null -> {}
    }
    scope.launch { tell() }
  }

  /** The newest that is about the same, which can be another when they come in another order. */
  private fun show(alert: PhoneAlert, rings: Boolean) = scope.launch {
    memory.language?.let { speak(it) }
    notifications.show(inbox.all.first { it.alert.matter == alert.matter }, rings)
  }

  suspend fun answer(event: String, right: Boolean) {
    val alert = alert(event) ?: return
    inbox.judge(alert, right)
    notifications.remove(alert.matter)
    withTimeoutOrNull(8.seconds) { tell() }
  }

  private suspend fun tell() = memory.ask { inbox.tell(it) }

  companion object {
    private var only: Alerts? = null
    fun of(context: Context) = only ?: Alerts(context.applicationContext).also { only = it }
  }
}

/** A picture out of a clip, of a kind that every phone shows. */
private fun still(clip: String): ByteArray? {
  val reader = MediaMetadataRetriever()
  try {
    reader.setDataSource(clip)
    val picture = reader.frameAtTime ?: return null
    return ByteArrayOutputStream().also { picture.compress(Bitmap.CompressFormat.JPEG, 90, it) }.toByteArray()
  } finally {
    reader.release()
  }
}

/** Hears from the push service, on threads that are not the main one too. */
class AlertService : PushService() {
  private fun tell(what: Alerts.() -> Unit) {
    MainScope().launch { Alerts.of(this@AlertService).what() }
  }

  override fun onMessage(message: PushMessage, instance: String) {
    // What is not encrypted for this phone is not of its server.
    if (message.decrypted) tell { take(message.content) }
  }

  override fun onNewEndpoint(endpoint: PushEndpoint, instance: String) {
    val keys = endpoint.pubKeySet ?: return
    tell { reachedAt(Subscription(endpoint.url, keys.pubKey, keys.auth)) }
  }

  override fun onRegistrationFailed(reason: FailedReason, instance: String) = tell { notReached(reason) }

  /** The app asks for them again when it is opened. */
  override fun onUnregistered(instance: String) = Unit
}

/** Hears what a person answers to a notification. */
class AnswerReceiver : BroadcastReceiver() {
  override fun onReceive(context: Context, intent: Intent) {
    val answered = goAsync()
    MainScope().launch {
      Alerts.of(context).answer(intent.getStringExtra(EVENT)!!, intent.getBooleanExtra(RIGHT, false))
      answered.finish()
    }
  }
}
