package com.eschouten.aidetector.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Search
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.PrimaryTabRow
import androidx.compose.material3.Tab
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.api.FactKind
import com.eschouten.aidetector.api.Naming
import com.eschouten.aidetector.api.NamedIndividual
import com.eschouten.aidetector.api.Seen
import com.eschouten.aidetector.api.Sighting
import com.eschouten.aidetector.api.Suspect
import com.eschouten.aidetector.api.discard
import com.eschouten.aidetector.api.factList
import com.eschouten.aidetector.api.facts
import com.eschouten.aidetector.api.kinds
import com.eschouten.aidetector.api.name
import com.eschouten.aidetector.api.names
import com.eschouten.aidetector.api.overview
import com.eschouten.aidetector.api.removeName
import com.eschouten.aidetector.api.seen
import com.eschouten.aidetector.api.sighting
import com.eschouten.aidetector.api.sightingPicture
import com.eschouten.aidetector.api.unname
import kotlinx.coroutines.delay
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.doubleOrNull

/** Who is known, who is where now, and which names to look at again. */
@Composable
fun IdentitiesScreen(chosen: String?) {
  val navigator = LocalNavigator.current
  val kinds = rememberLoad { kinds().filter { it.followed } }
  val all = kinds.value.orEmpty()
  var kind by remember(all) { mutableStateOf(chosen?.takeIf { c -> all.any { it.id == c } } ?: all.firstOrNull()?.id) }
  val overview = rememberLoad(kind) { kind?.let { overview(it) } }
  val seen = rememberLoad(kind) { kind?.let { seen(it) } }
  var search by remember { mutableStateOf("") }
  LaunchedEffect(kind) {
    while (true) {
      delay(10_000)
      seen.reload()
    }
  }
  Page(w("identities.title", "Identities"), scroll = false, actions = {
    IconButton(onClick = { navigator.goOpen(Part.Settings, Route.Recognition) }) {
      Icon(Icons.Default.Tune, w("identities.settings", "Recognising"))
    }
  }) {
    if (all.size > 1) PrimaryTabRow(all.indexOfFirst { it.id == kind }.coerceAtLeast(0)) {
      all.forEach { one -> Tab(one.id == kind, { kind = one.id }, text = { Text(kindPlural(one.id)) }) }
    }
    ProblemNote(overview.problem ?: seen.problem)
    val current = kind ?: run { Busy(); return@Page }
    val named = overview.value?.named.orEmpty()
      .filter { search.isBlank() || it.name.contains(search.trim(), ignoreCase = true) }
    LazyVerticalGrid(GridCells.Adaptive(170.dp), Modifier.fillMaxSize(),
      horizontalArrangement = Arrangement.spacedBy(10.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
      seen.value?.let { now ->
        item(span = { GridItemSpan(maxLineSpan) }) { Now(now) }
        if (now.suspects.isNotEmpty()) item(span = { GridItemSpan(maxLineSpan) }) {
          Suspects(current, now.suspects) { overview.reload(); seen.reload() }
        }
      }
      item(span = { GridItemSpan(maxLineSpan) }) {
        Row(verticalAlignment = Alignment.CenterVertically) {
          Text(w.count("identities.named", overview.value?.named?.size ?: 0, "{n} with a name", "{n} with a name"),
            Modifier.weight(1f), style = MaterialTheme.typography.titleMedium)
          OutlinedTextField(search, { search = it }, Modifier.width(220.dp), singleLine = true,
            leadingIcon = { Icon(Icons.Default.Search, null) }, placeholder = { Text(w("identities.search", "Find a name")) })
        }
      }
      if (overview.value?.named?.isEmpty() == true) item(span = { GridItemSpan(maxLineSpan) }) {
        Note(w("identities.none", "No one has a name yet. Open a camera and tap an outlined {kind} to give it one.",
          "kind" to kindName(current).lowercase()))
      }
      items(named, key = { it.name }) { individual ->
        IndividualTile(individual, seen.value?.last?.get(individual.name)?.let { "${it.camera} · ${moment(it.seen)}" }) {
          navigator.open(Route.Individual(current, individual.name))
        }
      }
    }
  }
}

/** Who is on each camera now. */
@Composable
private fun Now(seen: Seen) {
  val navigator = LocalNavigator.current
  Section(w("identities.now", "Now")) {
    if (seen.cameras.isEmpty()) Text(w("identities.no_cameras", "No camera follows them yet."))
    seen.cameras.forEach { camera ->
      Row(Modifier.fillMaxWidth().clickable { navigator.goOpen(Part.Live, Route.Camera(camera.id)) }.padding(vertical = 4.dp),
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(camera.name, Modifier.width(140.dp), style = MaterialTheme.typography.titleSmall)
        FlowRow(Modifier.weight(1f), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
          camera.names.forEach { AssistChip(onClick = {}, label = { Text(it) }) }
          if (camera.unnamed > 0) AssistChip(onClick = { navigator.goOpen(Part.Live, Route.Camera(camera.id)) },
            label = { Text(w.count("identities.unnamed", camera.unnamed, "{n} without a name", "{n} without a name")) })
          if (camera.names.isEmpty() && camera.unnamed == 0) Text(w("identities.nobody", "Nobody"),
            color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
      }
    }
  }
}

/** Names the detector doubts: keep them, take its suggestion, or throw the sighting away. */
@Composable
private fun Suspects(kind: String, suspects: List<Suspect>, changed: () -> Unit) {
  val attempt = rememberAttempt()
  val session = LocalSession.current
  Section(w("identities.suspects", "Look at these again")) {
    Text(w("identities.suspects_text", "These look more like another than the name they were given."),
      color = MaterialTheme.colorScheme.onSurfaceVariant)
    suspects.forEach { suspect ->
      Row(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically) {
        SightingPicture(suspect.sighting, Modifier.width(120.dp))
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(6.dp)) {
          Text(w("identities.suspect", "Named {given}, looks like {suggested}", "given" to suspect.given, "suggested" to suspect.suggested))
          FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(onClick = { attempt.run(false) { session.api.name(kind, Naming(listOf(suspect.sighting.id), suspect.given)); changed() } }) {
              Text(w("identities.keep", "It is {name}", "name" to suspect.given))
            }
            Button(onClick = { attempt.run(false) { session.api.name(kind, Naming(listOf(suspect.sighting.id), suspect.suggested)); changed() } }) {
              Text(w("identities.take", "It is {name}", "name" to suspect.suggested))
            }
            TextButton(onClick = { attempt.run(false) { session.api.discard(kind, listOf(suspect.sighting.id)); changed() } }) {
              Text(w("identities.discard", "Throw away"))
            }
          }
        }
      }
    }
    ProblemNote(attempt.problem)
  }
}

@Composable
private fun IndividualTile(individual: NamedIndividual, last: String?, open: () -> Unit) {
  Card(Modifier.fillMaxWidth().clickable(onClick = open)) {
    individual.shown.firstOrNull()?.let { SightingPicture(it, Modifier.fillMaxWidth()) }
    Column(Modifier.padding(10.dp)) {
      Text(individual.name, style = MaterialTheme.typography.titleMedium)
      Text(last ?: w.count("identities.days", individual.days, "Seen on {n} day", "Seen on {n} days"),
        style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant, maxLines = 1)
    }
  }
}

/** One of a sighting's pictures, whole, with the outline of whom it is of. */
@Composable
fun SightingPicture(sighting: Sighting, modifier: Modifier = Modifier, picture: Int = 0) {
  val bitmap = rememberRemoteBitmap(api.sightingPicture(sighting.kind, sighting.id, "crop-${picture + 1}.jpg"))
  val outline = sighting.outlines.getOrNull(picture).orEmpty()
  Box(modifier.aspectRatio(1f).background(MaterialTheme.colorScheme.surfaceVariant)) {
    if (bitmap != null) Canvas(Modifier.fillMaxSize()) {
      val scale = minOf(size.width / bitmap.width, size.height / bitmap.height)
      val left = (size.width - bitmap.width * scale) / 2
      val top = (size.height - bitmap.height * scale) / 2
      drawImage(bitmap, dstOffset = IntOffset(left.toInt(), top.toInt()),
        dstSize = IntSize((bitmap.width * scale).toInt(), (bitmap.height * scale).toInt()))
      if (outline.size > 2) {
        val path = Path().apply {
          outline.forEachIndexed { i, (x, y) ->
            if (i == 0) moveTo(left + x * scale, top + y * scale) else lineTo(left + x * scale, top + y * scale)
          }
          close()
        }
        drawPath(path, Color.Black.copy(alpha = 0.6f), style = Stroke(4.dp.toPx()))
        drawPath(path, Color(0xFFF2D94E), style = Stroke(2.dp.toPx()))
      }
    }
  }
}

/** One individual: what is known of it, and its sightings to take its name off. */
@Composable
fun IndividualScreen(kind: String, name: String, back: () -> Unit) {
  val overview = rememberLoad(kind) { overview(kind) }
  val facts = rememberLoad(kind, name) { facts(kind, name) }
  val known = rememberLoad(kind) { factList(kind) }
  val attempt = rememberAttempt()
  val session = LocalSession.current
  val navigator = LocalNavigator.current
  var removing by remember { mutableStateOf(false) }
  var renaming by remember { mutableStateOf(false) }
  val individual = overview.value?.named?.find { it.name == name }
  Page(name, back, actions = {
    TextButton(onClick = { renaming = true }) { Text(w("individual.rename", "Rename")) }
    IconButton(onClick = { removing = true }) { Icon(Icons.Default.Delete, w("individual.remove", "Take the name off")) }
  }) {
    ProblemNote(overview.problem ?: attempt.problem)
    val values = facts.value.orEmpty()
    if (values.isNotEmpty()) Section(w("individual.facts", "What is known")) {
      known.value.orEmpty().filter { it.id in values }.forEach { fact ->
        Detail(factName(fact.id), factValue(fact, values.getValue(fact.id)))
      }
    }
    if (individual == null && !overview.loading) Note(w("individual.gone", "No sightings carry this name any more."))
    individual?.let { one ->
      if (one.provided) Note(w("individual.provided", "A connected system or a reader gave this name."))
      Section(w.count("individual.sightings", one.ids.size, "{n} sighting", "{n} sightings")) {
        Text(w("individual.sightings_text", "Open a sighting that is someone else to take the name off it."),
          color = MaterialTheme.colorScheme.onSurfaceVariant)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
          one.shown.forEach { sighting ->
            Column(Modifier.width(140.dp).clickable { navigator.open(Route.Sighting(kind, sighting.id)) }) {
              SightingPicture(sighting, Modifier.fillMaxWidth())
              Text(moment(sighting.seen), style = MaterialTheme.typography.labelMedium)
            }
          }
        }
      }
    }
  }
  if (removing) AlertDialog(
    onDismissRequest = { removing = false },
    title = { Text(w("individual.remove_title", "Take the name {name} off?", "name" to name)) },
    text = { Text(w("individual.remove_text", "Its sightings stay, without a name, to be named again.")) },
    confirmButton = { Button(onClick = { attempt.run(false) { session.api.removeName(kind, name); back() } }) { Text(w("individual.remove", "Take the name off")) } },
    dismissButton = { TextButton(onClick = { removing = false }) { Text(w("common.cancel", "Cancel")) } },
  )
  if (renaming) RenameDialog(kind, name, individual?.ids.orEmpty(), { renaming = false }) { new ->
    renaming = false
    navigator.back()
    navigator.open(Route.Individual(kind, new))
  }
}

@Composable
private fun RenameDialog(kind: String, name: String, sightings: List<String>, close: () -> Unit, renamed: (String) -> Unit) {
  val attempt = rememberAttempt()
  val session = LocalSession.current
  var typed by remember { mutableStateOf(name) }
  AlertDialog(
    onDismissRequest = close,
    title = { Text(w("individual.rename_title", "Another name for {name}", "name" to name)) },
    text = {
      Column {
        OutlinedTextField(typed, { typed = it }, singleLine = true, label = { Text(w("name.field", "Name or number")) })
        ProblemNote(attempt.problem)
      }
    },
    confirmButton = {
      Button(onClick = { attempt.run(false) { renamed(session.api.name(kind, Naming(sightings, typed.trim())).name) } },
        enabled = typed.isNotBlank() && typed.trim() != name && sightings.isNotEmpty()) { Text(w("name.save", "Name")) }
    },
    dismissButton = { TextButton(onClick = close) { Text(w("common.cancel", "Cancel")) } },
  )
}

/** One sighting: its pictures and outlines, what a reader read on it, and who it is. */
@Composable
fun SightingScreen(kind: String, id: String, back: () -> Unit) {
  val sighting = rememberLoad(kind, id) { sighting(kind, id) }
  val names = rememberLoad(kind) { names(kind) }
  val attempt = rememberAttempt()
  val session = LocalSession.current
  var typed by remember(sighting.value?.name) { mutableStateOf(sighting.value?.name.orEmpty()) }
  Page(sighting.value?.let { moment(it.seen) } ?: "", back) {
    ProblemNote(sighting.problem ?: attempt.problem)
    val one = sighting.value ?: run { Busy(); return@Page }
    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
      val shown = Sighting(one.kind, one.id, one.seen, one.crops, one.outlines)
      (0 until one.crops).forEach { picture -> SightingPicture(shown, Modifier.width(200.dp), picture) }
    }
    one.reads.forEach { read -> Note(w("sighting.read", "{reader} read {name}", "reader" to read.reader, "name" to read.name)) }
    Section(w("sighting.who", "Who is this?")) {
      OutlinedTextField(typed, { typed = it }, Modifier.fillMaxWidth(), singleLine = true, label = { Text(w("name.field", "Name or number")) })
      FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        names.value.orEmpty().filter { typed.isNotBlank() && it.contains(typed, true) && it != typed }.take(6).forEach {
          AssistChip(onClick = { typed = it }, label = { Text(it) })
        }
      }
      FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Button(onClick = { attempt.run(false) { session.api.name(kind, Naming(listOf(id), typed.trim())); sighting.reload() } },
          enabled = typed.isNotBlank() && typed.trim() != one.name) { Text(w("name.save", "Name")) }
        if (one.name != null) OutlinedButton(onClick = { attempt.run(false) { session.api.unname(kind, listOf(id)); sighting.reload() } }) {
          Text(w("sighting.unname", "Not {name}", "name" to one.name))
        }
        TextButton(onClick = { attempt.run(false) { session.api.discard(kind, listOf(id)); back() } }) {
          Text(w("identities.discard", "Throw away"))
        }
      }
    }
  }
}

/** A fact's name, as the app has words for it. */
@Composable
fun factName(id: String): String = when (id) {
  "name" -> w("fact.name", "Name")
  "group" -> w("fact.group", "Group")
  "lactation" -> w("fact.lactation", "Lactation")
  "calvingDate" -> w("fact.calvingDate", "Calved")
  "daysInMilk" -> w("fact.daysInMilk", "Days in milk")
  "reproduction" -> w("fact.reproduction", "Breeding")
  "daysSinceHeat" -> w("fact.daysSinceHeat", "Since last heat")
  "daysSinceInsemination" -> w("fact.daysSinceInsemination", "Since insemination")
  "inseminationsThisLactation" -> w("fact.inseminationsThisLactation", "Inseminations this lactation")
  "expectedCalving" -> w("fact.expectedCalving", "Expected to calve")
  "dryOffDate" -> w("fact.dryOffDate", "Dry off")
  "birthDate" -> w("fact.birthDate", "Born")
  "lifeNumber" -> w("fact.lifeNumber", "Life number")
  else -> id
}

@Composable
private fun factValue(fact: FactKind, value: JsonPrimitive): String = when {
  fact.type == "choice" -> when (value.content) {
    "open" -> w("choice.open", "Open")
    "inseminated" -> w("choice.inseminated", "Inseminated")
    "pregnant" -> w("choice.pregnant", "Pregnant")
    "doNotBreed" -> w("choice.doNotBreed", "Do not breed")
    else -> value.content
  }
  fact.type == "date" -> localTime(value.content)?.let { "${it.day} ${month(it.month.ordinal + 1)} ${it.year}" }
    ?: kotlinx.datetime.LocalDate.parse(value.content.take(10)).let { "${it.day} ${month(it.month.ordinal + 1)} ${it.year}" }
  fact.unit == "day" -> w.count("fact.days", value.doubleOrNull?.toInt() ?: 0, "{n} day", "{n} days")
  else -> value.content
}
