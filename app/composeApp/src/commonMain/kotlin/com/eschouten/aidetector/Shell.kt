// The frame of the app: the way to everything in it, and beside that as many of its pages as there is
// room for. A phone shows one at a time.
package com.eschouten.aidetector

import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.text.TextAutoSize
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.VerticalDivider
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveableStateHolder
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.navigation3.runtime.NavEntry
import androidx.navigation3.ui.NavDisplay
import androidx.navigationevent.NavigationEventInfo
import androidx.navigationevent.compose.NavigationBackHandler
import androidx.navigationevent.compose.rememberNavigationEventState
import com.eschouten.aidetector.resources.Res
import com.eschouten.aidetector.resources.mark
import com.eschouten.aidetector.screens.DaysPage
import com.eschouten.aidetector.screens.EditPage
import com.eschouten.aidetector.screens.LocalAttention
import com.eschouten.aidetector.screens.MonitoringSheet
import com.eschouten.aidetector.screens.NightAlarm
import com.eschouten.aidetector.screens.OnePart
import com.eschouten.aidetector.screens.RecordingsPage
import com.eschouten.aidetector.screens.SearchPart
import com.eschouten.aidetector.screens.SettingPage
import com.eschouten.aidetector.screens.SettingsList
import com.eschouten.aidetector.screens.SetupPage
import com.eschouten.aidetector.screens.SitePart
import com.eschouten.aidetector.screens.TodayPart
import com.eschouten.aidetector.screens.attention
import com.eschouten.aidetector.screens.shownKinds
import com.eschouten.aidetector.screens.site
import com.eschouten.aidetector.screens.title
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.Ask
import com.eschouten.aidetector.ui.Fixed
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.LocalBack
import com.eschouten.aidetector.ui.LocalRoom
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.Room
import com.eschouten.aidetector.ui.Space
import org.jetbrains.compose.resources.painterResource

@Composable
fun Shell(pages: Pages) = BoxWithConstraints(Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background)) {
  var monitoring by remember { mutableStateOf(false) }
  val room = Room(maxWidth)
  val setup = pages.current as? Route.Setup
  CompositionLocalProvider(LocalRoom provides room, LocalAttention provides attention()) {
    val show: @Composable (Route) -> Unit = { Show(it) { monitoring = true } }
    when {
      setup != null -> Box(Modifier.safeDrawingPadding()) { SetupPage(setup.step) }
      room.phone -> Phone(pages, show)
      else -> Beside(pages, show)
    }
    if (setup == null) NightAlarm()
    if (monitoring) MonitoringSheet { monitoring = false }
    if (pages.leaving != null) Ask(
      t("Leave without saving?"), t("What you changed on this page is lost."), t("Leave"),
      onYes = { pages.answer(leave = true) },
      onNo = { pages.answer(leave = false) },
    )
  }
}

@Composable
private fun Show(route: Route, onMonitoring: () -> Unit) = when (route) {
  Route.Today -> TodayPart(onMonitoring)
  is Route.Site -> SitePart(route.view)
  is Route.Recordings -> RecordingsPage(route.filter)
  Route.Search -> SearchPart()
  is Route.One -> OnePart(route.kind, route.name)
  Route.Days -> DaysPage()
  Route.Settings -> SettingsList()
  is Route.Setting -> SettingPage(route.page)
  is Route.Edit -> EditPage(route.what, route.id)
  is Route.Setup -> SetupPage(route.step)
}

/** The pages by which one goes through what is recorded or seen share where they were scrolled to. */
private fun Route.kept() = if (this is Route.Site) "site/${view?.let { it::class.simpleName }}" else address()

/** One at a time, with the way to the others at the bottom, and what is set over them. */
@Composable
private fun Phone(pages: Pages, show: @Composable (Route) -> Unit) {
  val over = pages.open.takeLastWhile { it !is Route.Part }
  val kept = rememberSaveableStateHolder()
  NavDisplay(
    listOf(Route.Today) + over,
    onBack = pages::back,
    entryProvider = { route ->
      NavEntry(route, route.address()) {
        if (route == Route.Today) Column(Modifier.safeDrawingPadding()) {
          val part = pages.open.lastOrNull { it is Route.Part } ?: Route.Today
          NavigationBackHandler(
            rememberNavigationEventState(NavigationEventInfo.None), isBackEnabled = over.isEmpty() && pages.open != listOf(Route.Today), onBackCompleted = pages::back,
          )
          Box(Modifier.weight(1f)) {
            CompositionLocalProvider(LocalBack provides if (pages.open.indexOf(part) > 0) pages::back else null) {
              kept.SaveableStateProvider(part.kept()) { show(part) }
            }
          }
          HorizontalDivider()
          Row(Modifier.fillMaxWidth().padding(horizontal = Space.xs)) { ways().forEach { To(it, pages, Modifier.weight(1f)) } }
        } else Box(Modifier.safeDrawingPadding()) {
          CompositionLocalProvider(LocalBack provides pages::back) { show(route) }
        }
      }
    },
  )
}

/** The way to everything at the left, and what is open with what it was opened from. */
@Composable
private fun Beside(pages: Pages, show: @Composable (Route) -> Unit) = Row(Modifier.safeDrawingPadding()) {
  val room = LocalRoom.current
  val session = LocalSession.current
  Column(Modifier.width(84.dp).fillMaxHeight().padding(vertical = Space.l), Arrangement.spacedBy(Space.xs), Alignment.CenterHorizontally) {
    Image(painterResource(Res.drawable.mark), null, Modifier.padding(bottom = Space.l).size(40.dp).clip(MaterialTheme.shapes.small))
    ways().forEach { To(it, pages) }
    Spacer(Modifier.weight(1f))
    To(Way(Route.Settings, t("Settings"), Icons.Settings), pages)
  }
  NavigationBackHandler(rememberNavigationEventState(NavigationEventInfo.None), isBackEnabled = pages.open != listOf(Route.Today), onBackCompleted = pages::back)
  val shown = beside(pages.open, room.wide, session.snapshot.shownKinds.isNotEmpty())
  // Each of them stays as it was left.
  val kept = rememberSaveableStateHolder()
  shown.forEachIndexed { index, route ->
    VerticalDivider()
    // What needs the most room gets what the others leave.
    val main = if (shown.first().isList) 1 else 0
    val width = if (index == main || shown.size == 1) Modifier.weight(1f) else Modifier.width(if (index == 0) 360.dp else 368.dp)
    val back: () -> Unit = { pages.close(route) }
    Box(width.fillMaxHeight()) {
      CompositionLocalProvider(LocalBack provides back.takeIf { leavable(route, shown, pages.open) }) {
        val page = if (route == Route.Search && index == 2) first() ?: route else route
        kept.SaveableStateProvider(page.kept()) { show(page) }
      }
    }
  }
}

/** It stands at the left of what is chosen in it. */
private val Route.isList get() = this == Route.Today || this == Route.Search || this == Route.Settings

/** What shows beside each other of the pages that are [open]: a list with what was chosen in it, or by
 *  itself what needs the room. What asks for a person has the cameras beside it, and where that is
 *  [wide] also one of those who have [names]. */
internal fun beside(open: List<Route>, wide: Boolean, names: Boolean): List<Route> {
  val current = open.last()
  if (current is Route.Setting || current is Route.Edit) return listOf(Route.Settings, current)
  if (current == Route.Settings) return listOf(current, Route.Setting(SettingsPage.entries.first()))
  val from = open.indexOfLast { it !is Route.Site && it !is Route.One }
  val chosen = open.drop(from + 1)
  val (site, one) = chosen.filterIsInstance<Route.Site>().lastOrNull() to chosen.filterIsInstance<Route.One>().lastOrNull()
  return when (val list = open.getOrNull(from)) {
    Route.Today -> if (wide) listOfNotNull(list, site ?: Route.Site(), one ?: Route.Search.takeIf { names }) else listOf(list, chosen.lastOrNull() ?: Route.Site())
    Route.Search -> listOfNotNull(list, chosen.lastOrNull())
    else -> if (chosen.isEmpty()) listOf(current) else if (wide) listOfNotNull(site, one) else listOf(chosen.last())
  }
}

/** It was opened over something that does not show beside it. */
private fun leavable(route: Route, shown: List<Route>, open: List<Route>): Boolean = open.indexOf(route) > 0 && when (route) {
  is Route.Setting -> false
  is Route.One -> shown.first() != Route.Search && !(shown.first() == Route.Today && shown.size > 2)
  is Route.Site -> route.view != null
  else -> !route.isList
}

/** Who shows as long as nobody is chosen: the first who asked for a person. */
@Composable
private fun first(): Route.One? {
  val asks = LocalAttention.current.value?.now?.firstOrNull { it.kind != null && it.who.size == 1 }
  var first by remember { mutableStateOf<Route.One?>(null) }
  LaunchedEffect(asks) { if (first == null && asks != null) first = Route.One(asks.kind!!, asks.who.single().name) }
  return first
}

// ---- the way to everything --------------------------------------------------------------

private class Way(val to: Route, val name: String, val icon: ImageVector)

/** Cameras and individuals by the words of what is watched here. */
@Composable
private fun ways(): List<Way> {
  val snapshot = LocalSession.current.snapshot
  val kinds = snapshot.shownKinds
  return listOfNotNull(
    Way(Route.Today, t("Today"), Icons.Home),
    Way(Route.Site(), snapshot.site, Icons.Live),
    Way(Route.Recordings(), t("Recordings"), Icons.Recordings),
    Way(Route.Search, kinds.singleOrNull()?.title ?: t("Names"), Icons.Names).takeIf { kinds.isNotEmpty() },
  )
}

/** Which of them leads to where one is. */
internal fun begun(open: List<Route>): Route = open.asReversed().firstNotNullOfOrNull {
  when (it) {
    Route.Today, Route.Search -> it
    is Route.Recordings -> Route.Recordings()
    Route.Settings, is Route.Setting, is Route.Edit -> Route.Settings
    else -> null
  }
} ?: Route.Site()

@Composable
private fun To(way: Way, pages: Pages, modifier: Modifier = Modifier) {
  val colors = MaterialTheme.colorScheme
  val chosen = begun(pages.open) == way.to
  Column(
    modifier.clip(MaterialTheme.shapes.medium).selectable(chosen, role = Role.Tab) { pages.start(way.to) }.fillMaxWidth().padding(vertical = Space.s, horizontal = 2.dp),
    Arrangement.spacedBy(Space.xs), Alignment.CenterHorizontally,
  ) {
    Box {
      Box(Modifier.size(56.dp, 34.dp).background(if (chosen) colors.primary else Color.Transparent, CircleShape), Alignment.Center) {
        Icon(way.icon, null, Modifier.size(24.dp), if (chosen) colors.onPrimary else colors.onSurfaceVariant)
      }
      val waiting = if (way.to == Route.Today) LocalAttention.current.value?.now.orEmpty().size else 0
      if (waiting > 0) Text(
        "$waiting", Modifier.align(Alignment.TopEnd).offset(x = 4.dp, y = (-4).dp).background(Fixed.now, CircleShape).widthIn(min = 20.dp).padding(horizontal = 6.dp),
        Color.White, textAlign = TextAlign.Center, style = MaterialTheme.typography.labelSmall,
      )
    }
    Text(
      way.name, color = if (chosen) colors.onSurface else colors.onSurfaceVariant, maxLines = 1, overflow = TextOverflow.Ellipsis,
      autoSize = TextAutoSize.StepBased(10.sp, 13.sp, 0.5.sp), style = MaterialTheme.typography.labelSmall,
    )
  }
}
