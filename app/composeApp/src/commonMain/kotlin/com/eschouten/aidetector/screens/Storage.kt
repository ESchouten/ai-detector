// What takes the disk's space, and making room.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.SettingsPage
import com.eschouten.aidetector.api.OldRemoval
import com.eschouten.aidetector.api.Storage
import com.eschouten.aidetector.api.Used
import com.eschouten.aidetector.texts.bytes
import com.eschouten.aidetector.texts.counted
import com.eschouten.aidetector.texts.day
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.texts.today
import com.eschouten.aidetector.ui.AskedButton
import com.eschouten.aidetector.ui.Block
import com.eschouten.aidetector.ui.Card
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.Note
import com.eschouten.aidetector.ui.Page
import com.eschouten.aidetector.ui.Pick
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.Section
import com.eschouten.aidetector.ui.Show
import com.eschouten.aidetector.ui.Space
import com.eschouten.aidetector.ui.Tone
import com.eschouten.aidetector.ui.even
import com.eschouten.aidetector.ui.loaded
import com.eschouten.aidetector.ui.rememberWork
import com.eschouten.aidetector.ui.shade
import kotlinx.datetime.DatePeriod
import kotlinx.datetime.minus

@Composable
fun StoragePage() {
  val session = LocalSession.current
  val storage = loaded("storage", session.revisions?.recordings) { session.api.storage() }
  val used = loaded("used", session.revisions?.recordings) { session.api.used() }
  Page(SettingsPage.Storage.title) {
    storage.Show { disk ->
      if (disk.low) Note(t("There is hardly any space left for new recordings. Remove old ones, or free up space in another way."), Tone.Bad, title = t("The disk is almost full"))
      Disk(disk, used.value)
    }
    OldRecordings()
    Models()
  }
}

/** How full the disk is, and with what. */
@Composable
private fun Disk(disk: Storage, used: Used?) = Card {
  Block {
    val ours = used?.let { listOf(it.recordings, it.individuals, it.models) } ?: listOf(0L, 0L, 0L)
    val parts = listOf(
      Triple(t("Recordings"), ours[0], MaterialTheme.colorScheme.primary),
      Triple(t("Names and their pictures"), ours[1], MaterialTheme.colorScheme.tertiary),
      Triple(t("Models"), ours[2], Tone.Warning.shade.ink),
      Triple(t("Everything else on this disk"), maxOf(0, disk.total - disk.free - ours.sum()), MaterialTheme.colorScheme.outline),
      Triple(t("Free"), disk.free, MaterialTheme.colorScheme.surfaceContainerHighest),
    )
    Row(verticalAlignment = Alignment.Bottom, horizontalArrangement = Arrangement.spacedBy(Space.s)) {
      Text(t("{size} free", "size" to bytes(disk.free)), style = MaterialTheme.typography.titleLarge)
      Quiet(t("of {size}", "size" to bytes(disk.total)))
    }
    Row(Modifier.fillMaxWidth().height(14.dp).clip(CircleShape), Arrangement.spacedBy(2.dp)) {
      parts.filter { it.second > 0 }.forEach { (_, size, color) ->
        // What is there can still be seen when it is little.
        Box(Modifier.weight(maxOf(size.toFloat() / disk.total, 0.006f)).fillMaxHeight().background(color))
      }
    }
    if (used == null) Quiet(t("Calculating the space…"))
    else parts.dropLast(1).forEach { (name, size, color) -> Part(name, size, color) }
  }
}

@Composable
private fun Part(name: String, size: Long, color: Color) = Row(
  horizontalArrangement = Arrangement.spacedBy(Space.m),
  verticalAlignment = Alignment.CenterVertically,
) {
  Box(Modifier.size(10.dp).clip(CircleShape).background(color))
  Text(name, Modifier.weight(1f), style = MaterialTheme.typography.bodyMedium)
  Text(bytes(size), style = MaterialTheme.typography.bodyMedium.even)
}

@Composable
private fun OldRecordings() {
  val session = LocalSession.current
  val today = today()
  val ages = listOf(
    today.minus(DatePeriod(days = 7)) to t("Older than a week"),
    today.minus(DatePeriod(months = 1)) to t("Older than a month"),
    today.minus(DatePeriod(months = 3)) to t("Older than three months"),
    today.minus(DatePeriod(months = 6)) to t("Older than half a year"),
    today.minus(DatePeriod(years = 1)) to t("Older than a year"),
  )
  var before by remember { mutableStateOf(ages[2].first) }
  val old = loaded("before/$before", session.revisions?.recordings) { session.api.recordingsBefore(before) }
  val work = rememberWork()
  Section(t("Old recordings"), t("Recordings are kept until you remove them.")) {
    Pick(t("Old recordings"), ages, before, { before = it }, icon = Icons.Day)
    ProblemNote(work.problem)
    old.Show { found ->
      if (found.count == 0) Quiet(t("There are none from before {day}.", "day" to day(before)))
      else {
        val all = counted(found.count, "{count} recording from before {day}", "{count} recordings from before {day}", "day" to day(before))
        Text(all, style = MaterialTheme.typography.bodyMedium)
        AskedButton(
          t("Remove these"), t("Remove old recordings?"),
          "$all. " + t("Their clips and pictures are deleted permanently. Names are kept."), t("Remove"), work, aside = false,
        ) { old.value = session.api.remove(OldRemoval(before, found.agreed)) }
      }
    }
  }
}

@Composable
private fun Models() {
  val session = LocalSession.current
  val api = session.api
  val work = rememberWork()
  var done by remember { mutableStateOf(false) }
  val watching = session.status.on
  Section(t("Models"), t("Models that are no longer used, and the versions made for this computer, can be removed.")) {
    ProblemNote(work.problem)
    if (done) Note(t("They are removed."), Tone.Good)
    val again = t("Getting ready then takes longer once: a few minutes, or more with an NVIDIA card.")
    AskedButton(
      t("Remove the models"), t("Remove the models?"),
      if (watching) "$again ${t("Watching stops until then.")}" else again, t("Remove"), work, aside = false,
    ) {
      // They can only go while the detector does not hold them.
      if (watching) session.take(api.stop())
      try {
        api.clearModels()
        done = true
      } finally {
        if (watching) session.take(api.start())
      }
    }
  }
}
