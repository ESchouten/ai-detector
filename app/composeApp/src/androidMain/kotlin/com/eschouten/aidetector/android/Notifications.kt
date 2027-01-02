package com.eschouten.aidetector.android

import android.annotation.SuppressLint
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.AudioAttributes
import android.provider.Settings
import androidx.core.app.NotificationChannelCompat
import androidx.core.app.NotificationCompat
import androidx.core.app.NotificationManagerCompat
import com.eschouten.aidetector.R
import com.eschouten.aidetector.api.PhoneAlert
import com.eschouten.aidetector.api.PhoneNotice
import com.eschouten.aidetector.app.Received
import com.eschouten.aidetector.texts.t

/** What the intents of a notification say. */
internal const val EVENT = "event"
internal const val RIGHT = "right"

private const val GREEN = 0xff2f6b4d.toInt()

/** How the phone shows alerts: one for all that is about the same, which can be answered right there. */
internal class Notifications(private val context: Context) {
  private val manager = NotificationManagerCompat.from(context)

  val allowed get() = manager.areNotificationsEnabled()

  fun remove(matter: String) = manager.cancel(matter, 0)

  fun show(received: Received, rings: Boolean) {
    val alert = received.alert
    // Whoever put it away does not get it back without something new.
    if (!rings && manager.activeNotifications.none { it.tag == alert.matter }) return
    val shown = NotificationCompat.Builder(context, channel(alert))
      .setContentTitle(alert.title).setContentText(alert.text)
      .setWhen(alert.at.toEpochMilliseconds()).setShowWhen(true)
      .setSilent(!rings)
      .setContentIntent(opening(alert))
      .addAction(0, t("Correct"), answering(alert, right = true))
      .addAction(0, t("Not right"), answering(alert, right = false))
    if (alert.go) shown.setCategory(NotificationCompat.CATEGORY_ALARM)
    received.picture?.let(BitmapFactory::decodeFile)?.let { picture ->
      shown.setLargeIcon(picture).setStyle(NotificationCompat.BigPictureStyle().bigPicture(picture).bigLargeIcon(null as Bitmap?))
    }
    show(alert.matter, shown)
  }

  fun show(notice: PhoneNotice) {
    val channel = NotificationChannelCompat.Builder("notices", NotificationManagerCompat.IMPORTANCE_DEFAULT).setName("AI Detector").build()
    manager.createNotificationChannel(channel)
    show("notice", NotificationCompat.Builder(context, channel.id).setContentTitle("AI Detector").setContentText(notice.text).setContentIntent(opening(null)))
  }

  // Without the permission nothing is shown, which is as the person wants it.
  @SuppressLint("MissingPermission")
  private fun show(tag: String, shown: NotificationCompat.Builder) =
    manager.notify(tag, 0, shown.setSmallIcon(R.drawable.notification).setColor(GREEN).setAutoCancel(true).build())

  /** A person sets the sound for each detector in the settings of the phone. Where somebody has to go
   *  and look at once, it sounds like the alarm clock, also when the phone is silent. */
  private fun channel(alert: PhoneAlert): String {
    val id = (if (alert.go) "go:" else "detector:") + alert.detector
    val channel = NotificationChannelCompat.Builder(id, NotificationManagerCompat.IMPORTANCE_HIGH).setName(alert.detectorName).setVibrationEnabled(true)
    if (alert.go) channel.setSound(Settings.System.DEFAULT_ALARM_ALERT_URI, AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_ALARM).build())
    manager.createNotificationChannel(channel.build())
    return id
  }

  private fun opening(alert: PhoneAlert?): PendingIntent {
    val app = context.packageManager.getLaunchIntentForPackage(context.packageName)!!
    val intent = app.addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP).putExtra(EVENT, alert?.event)
    return PendingIntent.getActivity(context, alert.hashCode(), intent, PendingIntent.FLAG_IMMUTABLE)
  }

  private fun answering(alert: PhoneAlert, right: Boolean): PendingIntent {
    val intent = Intent(context, AnswerReceiver::class.java).putExtra(EVENT, alert.event).putExtra(RIGHT, right)
    return PendingIntent.getBroadcast(context, (alert to right).hashCode(), intent, PendingIntent.FLAG_IMMUTABLE)
  }
}
