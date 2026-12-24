// What somebody sees who is woken: only what goes on, dark, and with buttons that one hits half asleep.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.eschouten.aidetector.api.Doing
import com.eschouten.aidetector.api.Matter
import com.eschouten.aidetector.texts.clock
import com.eschouten.aidetector.texts.here
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.Fixed
import com.eschouten.aidetector.ui.LivePicture
import com.eschouten.aidetector.ui.LocalRoom
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.Look
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.SideButton
import com.eschouten.aidetector.ui.Sign
import com.eschouten.aidetector.ui.Theme
import com.eschouten.aidetector.ui.rememberWork
import kotlin.time.Duration.Companion.hours
import kotlin.time.Instant
import kotlinx.datetime.TimeZone
import kotlinx.datetime.toInstant

/** It calls somebody now, or does so again. */
private fun Matter.calls(now: Instant): Boolean = go && when (state) {
  // Also just after [now], which moves on with the minute and by another clock.
  Matter.State.Open -> now - last.toInstant(TimeZone.currentSystemDefault()) < 1.hours
  Matter.State.Later -> again?.let { now - it in 0.hours..1.hours } == true
  else -> false
}

/** On a phone at night, over everything else, until somebody said what they do about it. */
@Composable
fun NightAlarm() {
  val attention = attention()
  val now = now()
  if (!LocalRoom.current.phone || now.here().hour in 6..21) return
  // What was said stays, for who wants to be sure of it.
  var said by remember { mutableStateOf<Matter?>(null) }
  var left by remember { mutableStateOf(emptySet<String>()) }
  val matter = said ?: attention.value?.now.orEmpty().firstOrNull { it.calls(now) && it.recordings.first() !in left } ?: return
  Theme(Look.Dark) {
    Alarm(matter, said != null, { said = it }) {
      said = null
      left = left + matter.recordings.first()
    }
  }
}

@Composable
private fun Alarm(matter: Matter, isSaid: Boolean, onSaid: (Matter) -> Unit, onLeave: () -> Unit) {
  val session = LocalSession.current
  val attention = attention()
  val work = rememberWork()
  var answer by remember { mutableStateOf("") }
  fun say(state: Doing.What, words: (Matter?) -> String) = work.start {
    val now = session.api.say(Doing(matter.recordings, state))
    attention.value = now
    answer = words((now.now + now.earlier).find { matter.recordings.first() in it.recordings })
    onSaid(matter)
  }
  BoxWithConstraints(Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background)) {
    Column(Modifier.heightIn(min = maxHeight).verticalScroll(rememberScrollState())) {
      session.snapshot.camera(matter.latest.camera)?.let { camera ->
        LivePicture(camera, Modifier.fillMaxWidth().height(this@BoxWithConstraints.maxHeight * 0.48f)) {
          Box(Modifier.safeDrawingPadding()) { OnPicture { Sign(t("Now, {camera}", "camera" to camera.name), live = true) } }
        }
      }
      Column(Modifier.padding(horizontal = 20.dp, vertical = 22.dp), Arrangement.spacedBy(14.dp)) {
        val style = MaterialTheme.typography.displayMedium
        FlowRow(horizontalArrangement = Arrangement.spacedBy(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp), itemVerticalAlignment = Alignment.CenterVertically) {
          Tagged(matter, 44.sp)
          Text(matter.called, Modifier.semantics { heading() }, style = style)
        }
        Quiet(t("Since {time}.", "time" to clock(matter.since.time)))
        MatterFacts(matter)
        ProblemNote(work.problem)
        Spacer(Modifier.height(6.dp))
        if (isSaid) {
          Text(answer, style = MaterialTheme.typography.titleLarge)
          SideButton(t("Back"), onLeave, Modifier.fillMaxWidth())
        } else {
          Quiet(t("Nobody is on the way yet."))
          Button(
            { say(Doing.What.Going) { t("You are going to look. Everybody sees that.") } }, Modifier.fillMaxWidth().heightIn(min = 68.dp),
            !work.busy, MaterialTheme.shapes.medium, ButtonDefaults.buttonColors(Fixed.yellow, Fixed.ink),
          ) { Text(t("I am going to look"), style = MaterialTheme.typography.titleMedium.copy(fontSize = 21.sp, lineHeight = 26.sp)) }
          Row(Modifier.height(IntrinsicSize.Min), Arrangement.spacedBy(10.dp)) {
            SideButton(
              t("Again in 15 min"), { say(Doing.What.Later) { it?.again?.let { at -> t("It rings again at {time}.", "time" to clock(at.here().time)) }.orEmpty() } },
              Modifier.weight(1f).fillMaxHeight(), enabled = !work.busy,
            )
            SideButton(t("Not right"), { say(Doing.What.Wrong) { t("This was a false alarm.") } }, Modifier.weight(1f).fillMaxHeight(), enabled = !work.busy)
          }
        }
      }
    }
  }
}
