// Saying who somebody is.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.SuggestionChip
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import com.eschouten.aidetector.api.Candidate
import com.eschouten.aidetector.api.Naming
import com.eschouten.aidetector.api.Point
import com.eschouten.aidetector.api.Reading
import com.eschouten.aidetector.api.Seen
import com.eschouten.aidetector.api.SightingDetail
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.Buttons
import com.eschouten.aidetector.ui.Chips
import com.eschouten.aidetector.ui.Field
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.MainButton
import com.eschouten.aidetector.ui.OutlinedPicture
import com.eschouten.aidetector.ui.Over
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.QuietButton
import com.eschouten.aidetector.ui.SideButton
import com.eschouten.aidetector.ui.Space
import com.eschouten.aidetector.ui.Work
import com.eschouten.aidetector.ui.loaded
import com.eschouten.aidetector.ui.rememberWork

/** Somebody of whom there is no more than pictures, and perhaps names. */
class Shown(override val sighting: String, override val name: String? = null, resembles: List<String> = emptyList()) : Seen {
  override val candidates = resembles.map { Candidate(it, 0.0) }
}

private const val PICTURES = 4
private const val SUGGESTED = 8

/** Who it is of whom there are pictures. It asks whether it is the one it looks most like, and
 *  for a name when it is not. */
@Composable
fun NamingSheet(kind: String, seen: Seen, onClose: () -> Unit) {
  val session = LocalSession.current
  val (api, its) = session.api to session.snapshot.kind(kind)
  val sighting = loaded("sighting/$kind/${seen.sighting}", session.revisions?.individuals) { api.sighting(kind, seen.sighting) }
  val work = rememberWork()
  val name = if (sighting.value == null) seen.name else sighting.value?.name
  val likely = seen.candidates.firstOrNull()?.name.takeIf { name == null }
  var other by remember(seen.sighting) { mutableStateOf(false) }

  fun give(name: String, confirmed: Boolean) = work.start {
    api.name(kind, Naming(listOf(seen.sighting), name, confirmed))
    onClose()
  }

  val asking = likely != null && !other
  Over(
    when {
      asking -> t("Is this {one} {name}?", "one" to its?.one.orEmpty(), "name" to likely)
      name != null -> its.called(name)
      else -> t("Who is this?")
    },
    onClose,
    detail = when {
      asking -> null
      name != null -> t("Is this not right? Fill in who it is.")
      its?.recognition?.recognises == true -> t("Give it a name or a number. From then on it is recognised.")
      else -> t("Give it a name or a number.")
    },
  ) {
    sighting.value?.let { Pictures(kind, it) }
    if (sighting.problem != null) Quiet(t("Its pictures are no longer available. Wait until it is in view again."))
    if (asking) {
      val known = loaded("individuals/$kind") { api.overview(kind) }.value?.individuals?.find { it.name == likely }?.shown.orEmpty()
      if (known.isNotEmpty()) {
        Quiet(t("This is {name}, on other days:", "name" to its.called(likely)))
        Row(horizontalArrangement = Arrangement.spacedBy(Space.s)) {
          Beside(known.map { api.picture(kind, it.id) to emptyList() })
        }
      }
      ProblemNote(work.problem)
      Buttons {
        MainButton(t("Yes"), { give(likely, true) }, busy = work.busy)
        SideButton(t("No"), { other = true })
      }
    } else {
      val reading = sighting.value?.readings?.find { it.name == name }
      if (reading != null) Read(kind, seen.sighting, reading)
      NameForm(kind, seen, name, work, { give(it, false) }) {
        work.start {
          api.unname(kind, listOf(seen.sighting))
          onClose()
        }
      }
    }
  }
}

/** Up to four pictures of the same size beside each other. */
@Composable
private fun RowScope.Beside(pictures: List<Pair<String, List<Point>>>) = repeat(PICTURES) { index ->
  val modifier = Modifier.weight(1f).aspectRatio(1f)
  pictures.getOrNull(index)?.let { (url, outline) ->
    OutlinedPicture(url, outline, null, modifier.clip(MaterialTheme.shapes.medium))
  } ?: Spacer(modifier)
}

@Composable
private fun Pictures(kind: String, sighting: SightingDetail) {
  val api = LocalSession.current.api
  Row(horizontalArrangement = Arrangement.spacedBy(Space.s)) {
    Beside(List(sighting.pictures) { api.picture(kind, sighting.id, "crop-${it + 1}.jpg") to sighting.outlines.getOrElse(it) { emptyList() } })
  }
}

/** The picture that its name was read from, and that part of it enlarged, to check the name. */
@Composable
private fun Read(kind: String, sighting: String, reading: Reading) {
  val api = LocalSession.current.api
  val (left, top, right, bottom) = reading.box.map(Int::toDouble)
  val around = listOf(Point(left, top), Point(right, top), Point(right, bottom), Point(left, bottom))
  Column(verticalArrangement = Arrangement.spacedBy(Space.s)) {
    Quiet(t("This name was read here:"))
    Row(horizontalArrangement = Arrangement.spacedBy(Space.s)) {
      fun picture(which: String) = api.picture(kind, sighting, "read-${reading.reader}-$which.jpg")
      Beside(listOf(picture("picture") to around, picture("found") to emptyList()))
    }
  }
}

@Composable
private fun NameForm(kind: String, seen: Seen, name: String?, work: Work, onName: (String) -> Unit, onRemove: () -> Unit) {
  val api = LocalSession.current.api
  var typed by remember(seen.sighting) { mutableStateOf("") }
  val names = loaded("names/$kind") { api.names(kind) }.value.orEmpty()
  val save = { if (typed.isNotBlank()) onName(typed.trim()) }
  NameField(t("Name or number"), typed, { typed = it }, seen.candidates.map { it.name } + names - setOfNotNull(name), save)
  ProblemNote(work.problem)
  Buttons {
    MainButton(t("Save"), save, busy = work.busy, enabled = typed.isNotBlank())
    if (name != null) QuietButton(t("Remove this name"), onRemove, enabled = !work.busy)
  }
}

/** A name to fill in, with the ones there are to choose from. */
@Composable
fun NameField(label: String, value: String, onChange: (String) -> Unit, names: List<String>, onDone: () -> Unit) {
  Column(verticalArrangement = Arrangement.spacedBy(Space.xs)) {
    Field(label, value, { onChange(it.take(40)) }, onDone = onDone)
    val fitting = names.distinct().filter { it != value && it.contains(value.trim(), ignoreCase = true) }.take(SUGGESTED)
    Chips {
      fitting.forEach { name -> SuggestionChip({ onChange(name) }, { Text(name) }) }
    }
  }
}
