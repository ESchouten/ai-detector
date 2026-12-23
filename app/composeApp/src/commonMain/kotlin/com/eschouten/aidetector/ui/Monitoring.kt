package com.eschouten.aidetector.ui

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.api.CameraState
import com.eschouten.aidetector.api.CameraStatus
import com.eschouten.aidetector.api.Phase
import com.eschouten.aidetector.api.Readiness
import com.eschouten.aidetector.api.RuntimeStatus
import com.eschouten.aidetector.api.startMonitoring
import com.eschouten.aidetector.api.stopMonitoring

/** How it goes, in one line at the top: green while all is well, and what to do when it is not. */
@Composable
fun MonitoringBar() {
  val session = LocalSession.current
  val status by session.status.collectAsState()
  val connected by session.connected.collectAsState()
  val attempt = rememberAttempt()
  val current = status
  val colors = MaterialTheme.colorScheme
  val (tone, text) = when {
    !connected -> Tone.Warning to w("status.disconnected", "The detector's computer does not answer")
    current == null -> Tone.Busy to w("status.asking", "Asking how it goes…")
    else -> summary(current)
  }
  val background = when (tone) {
    Tone.Good -> colors.primaryContainer
    Tone.Busy -> colors.secondaryContainer
    Tone.Off -> colors.surfaceContainerHigh
    Tone.Warning -> colors.tertiaryContainer
    Tone.Bad -> colors.errorContainer
  }
  Column(Modifier.fillMaxWidth().background(background).padding(horizontal = 16.dp, vertical = 6.dp)) {
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
      if (tone == Tone.Busy) CircularProgressIndicator(Modifier.size(14.dp), strokeWidth = 2.dp)
      else Box(Modifier.size(10.dp).clip(CircleShape).background(toneColor(tone)))
      Text(text, Modifier.weight(1f), style = MaterialTheme.typography.bodyMedium)
      if (connected && current != null) {
        if (current.monitoring) TextButton(onClick = { attempt.run(false) { session.api.stopMonitoring() } }, enabled = !attempt.busy) {
          Text(w("status.pause", "Pause"))
        } else FilledTonalButton(onClick = { attempt.run(false) { session.api.startMonitoring() } }, enabled = !attempt.busy) {
          Text(w("status.start", "Start monitoring"))
        }
      }
    }
    AnimatedVisibility(attempt.problem != null) { ProblemNote(attempt.problem, Modifier.padding(vertical = 4.dp)) }
  }
}

enum class Tone { Good, Busy, Off, Warning, Bad }

@Composable
fun toneColor(tone: Tone): Color = when (tone) {
  Tone.Good -> Color(0xFF2E9E3A)
  Tone.Busy -> MaterialTheme.colorScheme.secondary
  Tone.Off -> MaterialTheme.colorScheme.outline
  Tone.Warning -> Color(0xFFE0A000)
  Tone.Bad -> MaterialTheme.colorScheme.error
}

/** The status in a few words, and how it goes. */
@Composable
fun summary(status: RuntimeStatus): Pair<Tone, String> {
  status.trouble?.let { trouble ->
    val restart = if (status.restartAt != null) " " + w("status.restarting", "It starts again by itself.") else ""
    return Tone.Bad to troubleText(trouble) + restart
  }
  if (!status.monitoring) return when (status.phase) {
    Phase.Stopping -> Tone.Busy to w("status.stopping", "Pausing…")
    else -> Tone.Off to w("status.paused", "Monitoring is paused")
  }
  val offline = status.cameras.count { it.state == CameraState.Offline || it.state == CameraState.Failed }
  return when (status.readiness) {
    Readiness.Preparing, Readiness.Idle -> Tone.Busy to (status.preparation?.reason?.let { reasonText(it) }
      ?: status.gettingReady?.let { reasonText(it) } ?: w("status.starting", "Starting…"))
    Readiness.Connecting -> Tone.Busy to w("status.connecting", "Connecting to the cameras…")
    Readiness.Failed -> Tone.Bad to w("status.failed", "Monitoring has stopped")
    Readiness.Monitoring, Readiness.Degraded -> when {
      offline > 0 -> Tone.Warning to w.count("status.offline", offline, "{n} camera is offline", "{n} cameras are offline")
      status.issues.isNotEmpty() -> Tone.Warning to w("status.issues", "Alerts could not all be delivered")
      status.storageLow != null -> Tone.Warning to w("status.storage_low", "The disk is almost full")
      status.notice != null -> Tone.Warning to reasonText(status.notice!!)
      else -> Tone.Good to w.count("status.monitoring", status.cameras.size, "Monitoring {n} camera", "Monitoring {n} cameras")
    }
  }
}

/** A camera's state as a word and a tone. */
@Composable
fun cameraState(camera: CameraStatus?): Pair<Tone, String> = when (camera?.state) {
  null -> Tone.Off to w("camera.not_watched", "Not watched by a detector")
  CameraState.Monitoring -> Tone.Good to w("camera.monitoring", "Monitoring")
  CameraState.Receiving -> if (camera.behind != null) Tone.Warning to w("camera.behind", "Falling behind")
    else Tone.Busy to w("camera.receiving", "Getting ready")
  CameraState.Connecting -> Tone.Busy to w("camera.connecting", "Connecting")
  CameraState.Offline -> Tone.Warning to (camera.offline?.let { reasonText(it) } ?: w("camera.offline", "Offline"))
  CameraState.Failed -> Tone.Bad to w("camera.failed", "Failed")
  CameraState.Paused -> Tone.Off to w("camera.paused", "Paused")
}
