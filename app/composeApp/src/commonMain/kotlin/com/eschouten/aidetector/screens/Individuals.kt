// Everyone of a kind, and each of them.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.LocalPages
import com.eschouten.aidetector.Route
import com.eschouten.aidetector.SettingsPage
import com.eschouten.aidetector.api.Candidate
import com.eschouten.aidetector.api.Doubt
import com.eschouten.aidetector.api.Filter
import com.eschouten.aidetector.api.Individual
import com.eschouten.aidetector.api.Kind
import com.eschouten.aidetector.api.Naming
import com.eschouten.aidetector.api.OnCamera
import com.eschouten.aidetector.api.Overview
import com.eschouten.aidetector.api.Seen
import com.eschouten.aidetector.api.Sighting
import com.eschouten.aidetector.app.Session
import com.eschouten.aidetector.texts.ago
import com.eschouten.aidetector.texts.capital
import com.eschouten.aidetector.texts.counted
import com.eschouten.aidetector.texts.day
import com.eschouten.aidetector.texts.here
import com.eschouten.aidetector.texts.name
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.texts.value
import com.eschouten.aidetector.ui.Ask
import com.eschouten.aidetector.ui.Buttons
import com.eschouten.aidetector.ui.Empty
import com.eschouten.aidetector.ui.Failed
import com.eschouten.aidetector.ui.Group
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.Line
import com.eschouten.aidetector.ui.LocalPlatform
import com.eschouten.aidetector.ui.LocalRoom
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.MainButton
import com.eschouten.aidetector.ui.MoreMenu
import com.eschouten.aidetector.ui.Note
import com.eschouten.aidetector.ui.Over
import com.eschouten.aidetector.ui.PageFrame
import com.eschouten.aidetector.ui.Picture
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.QuietButton
import com.eschouten.aidetector.ui.SearchField
import com.eschouten.aidetector.ui.Section
import com.eschouten.aidetector.ui.Show
import com.eschouten.aidetector.ui.SideButton
import com.eschouten.aidetector.ui.Space
import com.eschouten.aidetector.ui.Tone
import com.eschouten.aidetector.ui.even
import com.eschouten.aidetector.ui.loaded
import com.eschouten.aidetector.ui.pagePadding
import com.eschouten.aidetector.ui.rememberWork

/** From so many days on, somebody is recognised well: in other light, and from other sides. */
private const val WELL_KNOWN = 3

@Composable
private fun overview(kind: String) = LocalSession.current.let { session ->
  loaded("individuals/$kind", session.revisions?.individuals) { session.api.overview(kind) }
}

/** Numbers by their size, and words after them. */
private val order = compareBy<Individual>({ it.name.toLongOrNull() ?: Long.MAX_VALUE }, { it.name.lowercase() })

@Composable
fun IndividualsPage(id: String) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val platform = LocalPlatform.current
  val both = LocalRoom.current.both
  val kind = session.snapshot.kind(id)
  val overview = overview(id)
  val everyone = overview.value?.individuals.orEmpty()
  var sought by rememberSaveable { mutableStateOf("") }
  var removing by remember { mutableStateOf(false) }
  val work = rememberWork()
  PageFrame(
    kind?.title ?: id,
    detail = overview.value?.let { counted(everyone.size, "{count} with a name", "{count} with a name") },
    actions = {
      MoreMenu(
        *listOfNotNull(
          t("How they are recognised") to { pages.go(Route.Setting(SettingsPage.Recognising)) },
          if (everyone.isEmpty()) null else t("Save all their pictures") to {
            work.start { platform.save(session.api, session.api.namedPictures, "names.zip") }
          },
          if (everyone.isEmpty()) null else t("Forget them all") to { removing = true },
        ).toTypedArray(),
      )
    },
  ) {
    val shown = everyone.filter { sought.isBlank() || it.name.contains(sought.trim(), ignoreCase = true) }.sortedWith(order)
    val open = (pages.current as? Route.OneIndividual)?.name.takeIf { both }
    LazyVerticalGrid(
      if (both) GridCells.Fixed(1) else GridCells.Adaptive(300.dp),
      Modifier.fillMaxSize(),
      contentPadding = pagePadding(),
      horizontalArrangement = Arrangement.spacedBy(Space.l),
      verticalArrangement = Arrangement.spacedBy(Space.xs),
    ) {
      fun whole(key: String, content: @Composable () -> Unit) = item(key, { GridItemSpan(maxLineSpan) }) { content() }
      overview.problem?.let { whole("problem") { Failed(it, overview::reload) } }
      work.problem?.let { whole("work") { ProblemNote(it) } }
      overview.value?.let { value ->
        whole("before") {
          Column(Modifier.padding(bottom = Space.m), Arrangement.spacedBy(Space.xl)) {
            Suggested(value, kind)
            Doubts(id, kind, value.doubts)
            HereNow(value.cameras)
            if (everyone.size > 8) SearchField(t("Search a name or number"), sought, { sought = it }, Modifier.fillMaxWidth())
          }
        }
        if (everyone.isEmpty()) whole("nobody") { Nobody(kind) }
        else if (shown.isEmpty()) whole("nothing") { Quiet(t("Nobody has this name.")) }
      }
      items(shown, { it.name }) { one ->
        IndividualLine(session, id, one, one.name == open) { pages.go(Route.OneIndividual(id, one.name)) }
      }
    }
  }
  if (removing) Ask(
    t("Forget them all?"),
    t("Their names and all their pictures are deleted permanently. Whoever is seen after that starts anew."),
    t("Forget them all"),
    onYes = {
      work.start {
        session.api.removeIndividual(id, null)
        removing = false
        overview.reload()
      }
    },
    onNo = { removing = false },
    busy = work.busy,
  )
}

@Composable
private fun Nobody(kind: Kind?) {
  val pages = LocalPages.current
  val how = when {
    kind?.recognition == null -> t("Recognition is off. Turn it on in the settings.")
    kind.recognition.recognises -> t("Tap {a} on a camera and say who it is. From then on it is recognised.", "a" to kind.a)
    else -> t("Tap {a} on a camera and say who it is.", "a" to kind.a)
  }
  Empty(Icons.Names, t("No names yet."), how) {
    if (kind?.recognition == null) SideButton(t("How they are recognised"), { pages.go(Route.Setting(SettingsPage.Recognising)) })
    else MainButton(t("Look at the cameras"), { pages.start(Route.Live) }, icon = Icons.Live)
  }
}

/** Why nobody gets a name by itself yet. */
@Composable
private fun Suggested(overview: Overview, kind: Kind?) {
  if (overview.individuals.isEmpty() || kind?.recognition?.recognises != true) return
  val many = "many" to kind.many
  val text = when (overview.onlySuggested) {
    Overview.When.Always -> t("Names are only suggested for now, for you to confirm. This ends once enough {many} have been seen on several days.", many)
    Overview.When.ByDay -> t("By day, names are only suggested for now. This ends once enough {many} have been seen on several days.", many)
    Overview.When.AtNight -> t("In the dark, names are only suggested for now. This ends once enough {many} have been seen on several nights.", many)
    null -> return
  }
  Note(text)
}

/** Names from another system, given to who looks like someone else. A person knows best. */
@Composable
private fun Doubts(id: String, kind: Kind?, doubts: List<Doubt>) {
  val api = LocalSession.current.api
  if (doubts.isEmpty()) return
  var naming by remember { mutableStateOf<Seen?>(null) }
  val work = rememberWork()
  Section(t("Who is this really?"), t("These got a name, but look different from the others with that name.")) {
    ProblemNote(work.problem)
    doubts.forEach { doubt ->
      Row(horizontalArrangement = Arrangement.spacedBy(Space.m), verticalAlignment = Alignment.CenterVertically) {
        Picture(
          api.picture(id, doubt.sighting.id), null,
          Modifier.size(88.dp).clip(MaterialTheme.shapes.medium).clickable { naming = seen(doubt.sighting, doubt.given) },
        )
        Column(Modifier.weight(1f)) {
          Text(t("{given}, or {suggested}?", "given" to kind.called(doubt.given), "suggested" to doubt.suggested), style = MaterialTheme.typography.labelLarge)
          Buttons {
            listOf(doubt.given, doubt.suggested).forEach { name ->
              SideButton(name, { work.start { api.name(id, Naming(listOf(doubt.sighting.id), name)) } }, enabled = !work.busy)
            }
          }
        }
      }
    }
  }
  naming?.let { NamingSheet(id, it) { naming = null } }
}

private fun seen(which: Sighting, its: String): Seen = object : Seen {
  override val sighting = which.id
  override val name = its
  override val candidates = emptyList<Candidate>()
}

/** Where they are now, for who looks for one. */
@Composable
private fun HereNow(cameras: List<OnCamera>) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val some = cameras.filter { it.names.isNotEmpty() || it.unnamed > 0 }
  if (some.isNotEmpty()) Group(t("Now on camera")) {
    some.forEach { on ->
      val unnamed = on.unnamed.takeIf { it > 0 }?.let { counted(it, "{count} without a name", "{count} without a name") }
      Line(session.snapshot.cameraName(on.camera) ?: on.camera, (on.names + listOfNotNull(unnamed)).joinToString(), Icons.Live, onClick = { pages.go(Route.OneCamera(on.camera)) })
    }
  }
}

/** On a camera now, or when it last was. */
@Composable
private fun last(one: Individual, session: Session): String? = one.last?.let { last ->
  val camera = session.snapshot.cameraName(last.camera)
  capital(listOfNotNull(camera, ago(last.at)).joinToString(" · "))
}

@Composable
private fun IndividualLine(session: Session, kind: String, one: Individual, chosen: Boolean, onClick: () -> Unit) = Row(
  Modifier.fillMaxWidth().clip(MaterialTheme.shapes.medium)
    .background(if (chosen) MaterialTheme.colorScheme.secondaryContainer else Color.Transparent)
    .clickable(onClick = onClick).padding(Space.s),
  Arrangement.spacedBy(Space.m),
  Alignment.CenterVertically,
) {
  Picture(one.shown.firstOrNull()?.let { session.api.picture(kind, it.id) }, null, Modifier.size(56.dp).clip(MaterialTheme.shapes.small))
  Column(Modifier.weight(1f), Arrangement.spacedBy(1.dp)) {
    Text(one.name, maxLines = 1, overflow = TextOverflow.Ellipsis, style = MaterialTheme.typography.titleSmall.even)
    Text(
      last(one, session) ?: t("Not seen recently"), maxLines = 1, overflow = TextOverflow.Ellipsis,
      color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall,
    )
  }
}

// ---- one of them ------------------------------------------------------------------------

@Composable
fun IndividualPage(id: String, name: String) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val kind = session.snapshot.kind(id)
  val overview = overview(id)
  val one = overview.value?.individuals?.find { it.name == name }
  var renaming by remember { mutableStateOf(false) }
  var removing by remember { mutableStateOf(false) }
  val work = rememberWork()
  PageFrame(
    kind.called(name),
    actions = { if (one != null) MoreMenu(t("Give another name") to { renaming = true }, t("Forget") to { removing = true }) },
  ) {
    overview.Show(Modifier.padding(pagePadding())) {
      if (one == null) return@Show Empty(Icons.Names, t("This name no longer exists"), t("It was changed or removed."))
      Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(pagePadding()), Arrangement.spacedBy(Space.xl)) {
        ProblemNote(work.problem)
        WhereNow(id, name, one.last)
        if (kind?.recognition?.recognises == true && one.days < WELL_KNOWN) Note(
          counted(
            one.days,
            "Seen on {count} day so far. From three days on it is recognised well, also in other light.",
            "Seen on {count} days so far. From three days on it is recognised well, also in other light.",
          ),
        )
        Facts(id, name)
        Pictures(id, one)
        Records(id, name)
      }
    }
  }
  if (renaming && one != null) Rename(id, one, overview.value?.individuals.orEmpty().map { it.name }) { renamed ->
    renaming = false
    if (renamed != null) {
      overview.reload()
      pages.replace(Route.OneIndividual(id, renamed))
    }
  }
  if (removing) Ask(
    t("Forget {name}?", "name" to kind.called(name)),
    t("The name and all its pictures are deleted permanently."),
    t("Forget"),
    onYes = {
      work.start {
        session.api.removeIndividual(id, name)
        removing = false
        overview.reload()
        pages.back()
      }
    },
    onNo = { removing = false },
    busy = work.busy,
  )
}

@Composable
private fun Facts(kind: String, name: String) {
  val session = LocalSession.current
  if (session.snapshot.agrigate == null || session.snapshot.kind(kind)?.agrigate != true) return
  val facts = loaded("facts/$kind/$name") { session.api.facts(kind, name) }.value.orEmpty()
  if (facts.isNotEmpty()) Section(t("What Agrigate knows")) {
    FlowRow(horizontalArrangement = Arrangement.spacedBy(Space.xl), verticalArrangement = Arrangement.spacedBy(Space.l)) {
      facts.forEach { fact ->
        Column {
          Text(name(fact), color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall)
          Text(value(fact), style = MaterialTheme.typography.titleSmall.even)
        }
      }
    }
  }
}

/** The pictures it is recognised by, each a tap away from saying that it is somebody else. */
@Composable
private fun Pictures(kind: String, one: Individual) {
  val api = LocalSession.current.api
  var naming by remember { mutableStateOf<Seen?>(null) }
  Section(t("Pictures"), t("Tap a picture that does not belong here.")) {
    FlowRow(Modifier.fillMaxWidth(), Arrangement.spacedBy(Space.s), Arrangement.spacedBy(Space.s)) {
      one.shown.forEach { sighting ->
        Column(Modifier.size(132.dp, 156.dp), Arrangement.spacedBy(Space.xs)) {
          Picture(
            api.picture(kind, sighting.id), t("Seen {day}", "day" to day(sighting.seen.here().date)),
            Modifier.fillMaxWidth().aspectRatio(1f).clip(MaterialTheme.shapes.medium).clickable { naming = seen(sighting, one.name) },
          )
          Text(capital(day(sighting.seen.here().date)), color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall)
        }
      }
    }
    val more = one.sightings.size - one.shown.size
    if (more > 0) Quiet(counted(more, "And {count} more time that it was seen.", "And {count} more times that it was seen."))
  }
  naming?.let { NamingSheet(kind, it) { naming = null } }
}

/** What was recorded with it. */
@Composable
private fun Records(kind: String, name: String) {
  val pages = LocalPages.current
  val filter = Filter(kind = kind, individual = name)
  val listed = listed(filter)
  val items = listed.items.orEmpty().take(6)
  val names = categoryNames()
  if (items.isEmpty()) return
  val all = { pages.start(Route.Recordings(filter)) }
  Section(t("Its recordings"), action = { QuietButton(t("All"), all) }) {
    Column(Modifier.fillMaxWidth()) {
      items.forEach { recording ->
        RecordingLine(recording, names.of(recording), withDay = true) {
          all()
          pages.go(Route.OneRecording(recording.id))
        }
      }
    }
  }
}

/** Another name for all its pictures. One that somebody has already makes them the same. */
@Composable
private fun Rename(id: String, one: Individual, names: List<String>, onClose: (String?) -> Unit) {
  val session = LocalSession.current
  val kind = session.snapshot.kind(id)
  val work = rememberWork()
  var typed by remember { mutableStateOf("") }
  val same = names.find { it.equals(typed.trim(), ignoreCase = true) && it != one.name }
  fun save() = work.start { onClose(session.api.name(id, Naming(one.sightings, typed.trim())).name) }
  Over(
    t("Another name for {name}", "name" to kind.called(one.name)),
    { onClose(null) },
    detail = if (one.provided) t("Another system uses this name too, so it may come back.") else null,
  ) {
    NameField(t("Name or number"), typed, { typed = it }, if (typed.isBlank()) emptyList() else names - one.name, ::save)
    if (same != null) Note(t("{name} already exists. They are merged, with the pictures of both.", "name" to kind.called(same)), Tone.Warning)
    ProblemNote(work.problem)
    Buttons {
      MainButton(if (same == null) t("Save") else t("Merge"), ::save, busy = work.busy, enabled = typed.isNotBlank())
      QuietButton(t("Cancel"), { onClose(null) })
    }
  }
}
