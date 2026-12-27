// The three parts of the app beside each other, or on a phone one at a time, and the pages over them.
package com.eschouten.aidetector

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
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
import androidx.compose.material3.LocalContentColor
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
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.navigation3.runtime.NavEntry
import androidx.navigation3.ui.NavDisplay
import androidx.navigationevent.NavigationEventInfo
import androidx.navigationevent.compose.NavigationBackHandler
import androidx.navigationevent.compose.rememberNavigationEventState
import com.eschouten.aidetector.screens.MonitoringSheet
import com.eschouten.aidetector.screens.NightAlarm
import com.eschouten.aidetector.screens.OnePart
import com.eschouten.aidetector.screens.SearchPart
import com.eschouten.aidetector.screens.SitePart
import com.eschouten.aidetector.screens.TodayPart
import com.eschouten.aidetector.screens.attention
import com.eschouten.aidetector.screens.shownKinds
import com.eschouten.aidetector.screens.site
import com.eschouten.aidetector.texts.capital
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.Ask
import com.eschouten.aidetector.ui.Fixed
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.LocalBack
import com.eschouten.aidetector.ui.LocalRoom
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.Room
import com.eschouten.aidetector.ui.Space

@Composable
fun Shell(pages: Pages) = BoxWithConstraints(Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background)) {
  var monitoring by remember { mutableStateOf(false) }
  CompositionLocalProvider(LocalRoom provides Room(maxWidth)) {
    // The parts are one page together, which lies under all others.
    val over = pages.open.takeLastWhile { it !is Route.Part }
    NavDisplay(
      if (over.size < pages.open.size) listOf(Route.Today) + over else over.toList(),
      onBack = pages::back,
      entryProvider = { route ->
        NavEntry(route, route.address()) {
          if (route == Route.Today) Parts(pages) { monitoring = true }
          else Box(Modifier.safeDrawingPadding()) {
            CompositionLocalProvider(LocalBack provides if (route is Route.Setup) null else pages::back) { Show(route) }
          }
        }
      },
    )
    if (pages.current !is Route.Setup) NightAlarm()
    if (monitoring) MonitoringSheet { monitoring = false }
    if (pages.leaving != null) Ask(
      t("Leave without saving?"), t("What you changed on this page is lost."), t("Leave"),
      onYes = { pages.answer(leave = true) },
      onNo = { pages.answer(leave = false) },
    )
  }
}

/** What asks for a person, the site, and one of those in it. The ones without room for them are where
 *  the bar at the bottom, or somebody who is tapped, leads to. */
@Composable
private fun Parts(pages: Pages, onMonitoring: () -> Unit) {
  val room = LocalRoom.current
  val parts = pages.open.filterIsInstance<Route.Part>()
  val current = parts.last()
  val names = LocalSession.current.snapshot.shownKinds.isNotEmpty()
  NavigationBackHandler(rememberNavigationEventState(NavigationEventInfo.None), isBackEnabled = parts.size > 1, onBackCompleted = pages::back)
  // Each of them stays as it was left.
  val kept = rememberSaveableStateHolder()
  @Composable
  fun Part(part: Route.Part, modifier: Modifier = Modifier) = Box(modifier.fillMaxHeight()) {
    // What it was opened from is not always beside it, nor in the bar.
    val from = pages.open.getOrNull(pages.open.indexOf(part) - 1)
    val back = from != null && (from !is Route.Part || part is Route.One && !(room.wide && names))
    CompositionLocalProvider(LocalBack provides if (back) pages::back else null) {
      kept.SaveableStateProvider(if (part is Route.Site) "site" else part.address()) {
        when (part) {
          Route.Today -> TodayPart(onMonitoring)
          is Route.Site -> SitePart(part.view)
          is Route.One -> OnePart(part.kind, part.name)
        }
      }
    }
  }
  val site = parts.filterIsInstance<Route.Site>().lastOrNull() ?: Route.Site()
  Column(Modifier.safeDrawingPadding()) {
    when {
      room.phone -> {
        Part(current, Modifier.weight(1f))
        Bar(pages, current, names)
      }
      room.wide -> Row {
        Part(Route.Today, Modifier.width(392.dp))
        VerticalDivider()
        Part(site, Modifier.weight(1f))
        val one = parts.filterIsInstance<Route.One>().lastOrNull() ?: if (names) first() else null
        if (names || one != null) {
          VerticalDivider()
          Box(Modifier.width(384.dp)) { one?.let { Part(it) } ?: SearchPart() }
        }
      }
      else -> Row {
        Part(Route.Today, Modifier.width(380.dp))
        VerticalDivider()
        Part(if (current == Route.Today) site else current, Modifier.weight(1f))
      }
    }
  }
}

/** Who shows as long as nobody is chosen: the first who asked for a person. */
@Composable
private fun first(): Route.One? {
  val asks = attention().value?.now?.firstOrNull { it.kind != null && it.who.size == 1 }
  var first by remember { mutableStateOf<Route.One?>(null) }
  LaunchedEffect(asks) { if (first == null && asks != null) first = Route.One(asks.kind!!, asks.who.single().name) }
  return first
}

/** At the bottom of a phone, for a thumb. */
@Composable
private fun Bar(pages: Pages, open: Route.Part, names: Boolean) {
  val session = LocalSession.current
  val waiting = attention().value?.now.orEmpty().size
  HorizontalDivider()
  Row(Modifier.fillMaxWidth().padding(horizontal = Space.l, vertical = Space.m), Arrangement.spacedBy(Space.s)) {
    To(t("Today"), open == Route.Today, { pages.start(Route.Today) }) {
      if (waiting > 0) Text(
        "$waiting", Modifier.background(Fixed.now, CircleShape).widthIn(min = 24.dp).padding(horizontal = 7.dp, vertical = 2.dp),
        Color.White, style = MaterialTheme.typography.labelMedium,
      )
    }
    if (names) To(session.snapshot.shownKinds.singleOrNull()?.let { capital(it.one) } ?: t("Search"), open is Route.One, { pages.go(Route.Search) }, Modifier.weight(1f), Icons.Search)
    To(session.snapshot.site, open is Route.Site, { pages.start(Route.Site()) }, if (names) Modifier else Modifier.weight(1f))
  }
}

/** With an [icon], that says it alone where there is no room for the text. */
@Composable
private fun To(text: String, chosen: Boolean, onClick: () -> Unit, modifier: Modifier = Modifier, icon: ImageVector? = null, more: @Composable RowScope.() -> Unit = {}) {
  val colors = MaterialTheme.colorScheme
  CompositionLocalProvider(LocalContentColor provides if (chosen) colors.onPrimary else colors.onSecondaryContainer) {
    Row(
      modifier.heightIn(min = 54.dp).clip(MaterialTheme.shapes.medium).background(if (chosen) colors.primary else colors.secondaryContainer)
        .selectable(chosen, role = Role.Tab, onClick = onClick).padding(horizontal = 18.dp),
      Arrangement.spacedBy(Space.s, Alignment.CenterHorizontally),
      Alignment.CenterVertically,
    ) {
      var fits by remember(text) { mutableStateOf(true) }
      if (icon != null) Icon(icon, text.takeUnless { fits }, Modifier.size(24.dp))
      val style = MaterialTheme.typography.labelLarge
      if (fits) Text(
        text, Modifier.weight(1f, fill = false), maxLines = 1, overflow = TextOverflow.Ellipsis,
        onTextLayout = { fits = icon == null || !it.hasVisualOverflow }, autoSize = TextAutoSize.StepBased(12.sp, style.fontSize, 1.sp), style = style,
      )
      more()
    }
  }
}
