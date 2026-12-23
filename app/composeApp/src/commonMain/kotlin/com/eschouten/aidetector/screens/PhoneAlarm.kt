// The alarm that rings on phones, through the ntfy app.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import com.eschouten.aidetector.LocalPages
import com.eschouten.aidetector.Unsaved
import com.eschouten.aidetector.api.Alarm
import com.eschouten.aidetector.api.AlarmChange
import com.eschouten.aidetector.api.NewAlarm
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.AskedButton
import com.eschouten.aidetector.ui.Buttons
import com.eschouten.aidetector.ui.Group
import com.eschouten.aidetector.ui.IconAction
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.LocalPlatform
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.MainButton
import com.eschouten.aidetector.ui.Page
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.ScanCode
import com.eschouten.aidetector.ui.Section
import com.eschouten.aidetector.ui.Show
import com.eschouten.aidetector.ui.SideButton
import com.eschouten.aidetector.ui.Space
import com.eschouten.aidetector.ui.Step
import com.eschouten.aidetector.ui.SwitchLine
import com.eschouten.aidetector.ui.loaded
import com.eschouten.aidetector.ui.rememberWork

/** What to do on a phone before it rings. [onRung] is told that somebody heard it. */
@Composable
private fun Steps(alarm: Alarm, onRung: (() -> Unit)? = null) {
  val session = LocalSession.current
  val platform = LocalPlatform.current
  val testing = rememberWork()
  var rang by remember { mutableStateOf(false) }
  Step(1, t("Install the ntfy app on your phone")) {
    Buttons {
      SideButton("Google Play", { platform.open("https://play.google.com/store/apps/details?id=io.heckel.ntfy") }, icon = Icons.Phone)
      SideButton("App Store", { platform.open("https://apps.apple.com/app/ntfy/id1625396347") }, icon = Icons.Phone)
    }
  }
  Step(2, t("Subscribe it to your alarm")) {
    Quiet(t("In ntfy, tap + and fill in this name. Or read it from the code with the camera of a phone."))
    Row(verticalAlignment = Alignment.CenterVertically) {
      SelectionContainer { Text(alarm.topic, style = MaterialTheme.typography.titleMedium) }
      IconAction(Icons.Copy, t("Copy"), { platform.copy(alarm.topic) })
    }
    ScanCode(alarm.topic, t("Code with the name of the alarm"))
    SideButton(t("Open it in ntfy on this device"), { platform.open(alarm.link) }, icon = Icons.Link)
  }
  Step(3, t("Let it ring at night too")) {
    Quiet(t("On Android, open the settings of the phone, then Apps, ntfy, Notifications, Max priority, and turn on Override Do Not Disturb. In ntfy itself, turn on Keep alerting for highest priority: the alarm then rings until you respond."))
    Quiet(t("An iPhone shows the alarm and plays its sound once, but not while it is on silent."))
  }
  Step(4, t("Test the alarm")) {
    ProblemNote(testing.problem)
    Buttons {
      SideButton(if (rang) t("Ring again") else t("Ring now"), {
        testing.start {
          session.api.testAlarm(NewAlarm(alarm.topic))
          rang = true
        }
      }, icon = Icons.Alarm, busy = testing.busy)
      if (rang && onRung != null) MainButton(t("My phone rang"), onRung)
    }
  }
}

/** Sets the alarm up and saves it at once, for a page that is about something else. */
@Composable
fun NewAlarm(rungBy: List<String>, onSaved: () -> Unit) {
  val session = LocalSession.current
  val work = rememberWork()
  val new = loaded("new alarm", once = true) { session.api.newAlarm() }
  new.Show { alarm ->
    Steps(alarm) {
      work.start {
        session.take(session.api.save(AlarmChange(NewAlarm(alarm.topic), rungBy)))
        new.value = null
        onSaved()
      }
    }
    ProblemNote(work.problem)
  }
}

@Composable
fun AlarmEditor() {
  val session = LocalSession.current
  val pages = LocalPages.current
  val saved = session.snapshot.alarm
  val telling = session.snapshot.telling
  val work = rememberWork()
  val opened = remember { telling.filter { saved == null || it.alarm }.mapTo(mutableSetOf()) { it.id }.toSet() }
  var rungBy by remember { mutableStateOf(opened) }
  var outages by remember { mutableStateOf(saved?.outages == true) }
  Page(t("Phone alarm")) {
    if (saved == null) {
      NewAlarm(telling.map { it.id }) {}
      return@Page
    }
    val changed = rungBy != opened || outages != saved.outages
    Unsaved(changed)
    DetectorChoice(rungBy) { rungBy = it }
    Group {
      SwitchLine(t("Report when a camera stops working"), outages, { outages = it }, t("The phone shows it, without ringing."))
    }
    ProblemNote(work.problem)
    Buttons {
      MainButton(
        t("Save"),
        {
          work.start {
            session.take(session.api.save(AlarmChange(NewAlarm(saved.topic, outages), rungBy.toList())))
            pages.done()
          }
        },
        busy = work.busy,
        enabled = changed,
      )
      AskedButton(t("Turn the alarm off"), t("Turn the phone alarm off?"), t("Phones no longer ring. Messages on Telegram are not affected."), t("Turn off"), work) {
        session.take(session.api.removeAlarm())
        pages.done()
      }
    }
    Section(t("On another phone")) { Steps(saved) }
  }
}
