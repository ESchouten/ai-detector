// What stands around the pages: the way to the main ones, and how watching goes.
package com.eschouten.aidetector

import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.WindowInsetsSides
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.ime
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.only
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.text.TextAutoSize
import androidx.compose.material3.Badge
import androidx.compose.material3.BadgedBox
import androidx.compose.material3.Icon
import androidx.compose.material3.LocalTextStyle
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Text
import androidx.compose.material3.adaptive.ExperimentalMaterial3AdaptiveApi
import androidx.compose.material3.adaptive.layout.PaneScaffoldDirective
import androidx.compose.material3.adaptive.navigation.BackNavigationBehavior
import androidx.compose.material3.adaptive.navigation3.ListDetailSceneStrategy
import androidx.compose.material3.adaptive.navigation3.rememberListDetailSceneStrategy
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.getValue
import androidx.compose.runtime.movableContentOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.navigation3.runtime.NavEntry
import androidx.navigation3.ui.NavDisplay
import com.eschouten.aidetector.resources.Res
import com.eschouten.aidetector.resources.mark
import com.eschouten.aidetector.screens.MonitoringSheet
import com.eschouten.aidetector.screens.health
import com.eschouten.aidetector.screens.shownKinds
import com.eschouten.aidetector.screens.title
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.Ask
import com.eschouten.aidetector.ui.Dot
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.LocalBack
import com.eschouten.aidetector.ui.LocalRoom
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.Room
import com.eschouten.aidetector.ui.Space
import org.jetbrains.compose.resources.painterResource

/** A page that one can always go to. */
private class Place(val route: Route, val name: String, val icon: ImageVector, val chosen: ImageVector)

@Composable
private fun places(): List<Place> = buildList {
  add(Place(Route.Live, t("Live"), Icons.Live, Icons.LiveFilled))
  add(Place(Route.Recordings(), t("Recordings"), Icons.Recordings, Icons.RecordingsFilled))
  LocalSession.current.snapshot.shownKinds.forEach { add(Place(Route.Individuals(it.id), it.title, Icons.Names, Icons.NamesFilled)) }
  add(Place(Route.Settings, t("Settings"), Icons.Settings, Icons.SettingsFilled))
}

/** It leads to the page that is open. */
private fun Place.holds(open: Route): Boolean = when (open) {
  is Route.Recordings, is Route.OneRecording -> route is Route.Recordings
  is Route.Individuals -> route == open
  is Route.OneIndividual -> (route as? Route.Individuals)?.kind == open.kind
  Route.Settings, is Route.Setting, is Route.Edit -> route == Route.Settings
  else -> route == Route.Live
}

@Composable
fun Shell(pages: Pages) = BoxWithConstraints(Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background)) {
  val room = Room(maxWidth)
  var monitoring by remember { mutableStateOf(false) }
  // Keeps what the pages hold when a window gets another size, or a phone is turned.
  val content = remember { movableContentOf { Open(pages) { monitoring = true } } }
  CompositionLocalProvider(LocalRoom provides room) {
    when {
      pages.current is Route.Setup -> Box(Modifier.safeDrawingPadding()) { content() }
      // The bar has its colour down to the edge of the phone, and makes room for the keyboard.
      room.phone -> Column(Modifier.windowInsetsPadding(WindowInsets.safeDrawing.only(WindowInsetsSides.Top + WindowInsetsSides.Horizontal)).imePadding()) {
        Box(Modifier.weight(1f)) { content() }
        if (WindowInsets.ime.getBottom(LocalDensity.current) == 0) Bar(pages)
      }
      else -> Row(Modifier.safeDrawingPadding()) {
        if (room.wide) Side(pages) { monitoring = true } else Rail(pages) { monitoring = true }
        Box(Modifier.weight(1f)) { content() }
      }
    }
    if (monitoring) MonitoringSheet { monitoring = false }
    if (pages.leaving != null) Ask(
      t("Leave without saving?"), t("What you changed on this page is lost."), t("Leave"),
      onYes = { pages.answer(leave = true) },
      onNo = { pages.answer(leave = false) },
    )
  }
}

@OptIn(ExperimentalMaterial3AdaptiveApi::class)
@Composable
private fun Open(pages: Pages, onMonitoring: () -> Unit) {
  val both = LocalRoom.current.both
  val panes = PaneScaffoldDirective(
    maxHorizontalPartitions = if (both) 2 else 1,
    horizontalPartitionSpacerSize = 0.dp,
    maxVerticalPartitions = 1,
    verticalPartitionSpacerSize = 0.dp,
    defaultPanePreferredWidth = 400.dp,
    excludedBounds = emptyList(),
  )
  NavDisplay(
    pages.open,
    onBack = pages::back,
    sceneStrategies = listOf(rememberListDetailSceneStrategy(backNavigationBehavior = BackNavigationBehavior.PopLatest, directive = panes)),
    entryProvider = { route ->
      val place = when {
        route is Route.Main && route != Route.Live -> ListDetailSceneStrategy.listPane { Unchosen(route) }
        pages.hasList(route) -> ListDetailSceneStrategy.detailPane()
        else -> emptyMap()
      }
      NavEntry(route, route.address(), place) {
        // The list it was chosen from stands beside it, and the main pages can be gone to from anywhere.
        val under = pages.under(route)
        val back = under != null && !(both && route is Route.Detail && under is Route.Main && under != Route.Live) &&
          !(route is Route.Main && under == Route.Live)
        CompositionLocalProvider(LocalBack provides if (back) pages::back else null) { Show(route, onMonitoring) }
      }
    },
  )
}

// ---- the way to them --------------------------------------------------------------------

/** At the bottom of a phone, for a thumb. */
@Composable
private fun Bar(pages: Pages) {
  val health = LocalSession.current.health
  NavigationBar(containerColor = MaterialTheme.colorScheme.surfaceContainer) {
    places().forEach { place ->
      val chosen = place.holds(pages.current)
      NavigationBarItem(
        chosen, { pages.start(place.route) },
        icon = {
          BadgedBox({ if (place.route == Route.Live && health.alarming) Badge() }) { Icon(if (chosen) place.chosen else place.icon, null) }
        },
        label = { Word(place.name, LocalTextStyle.current) },
      )
    }
  }
}

@Composable
private fun Mark(modifier: Modifier = Modifier) = Image(painterResource(Res.drawable.mark), null, modifier.size(32.dp).clip(MaterialTheme.shapes.small))

/** The word under an icon, a little smaller in a language where it is long. */
@Composable
private fun Word(text: String, style: TextStyle) =
  Text(text, maxLines = 1, overflow = TextOverflow.Ellipsis, autoSize = TextAutoSize.StepBased(8.sp, style.fontSize, .5.sp), style = style)

/** Icons with a word under them. */
@Composable
private fun Rail(pages: Pages, onMonitoring: () -> Unit) = Column(
  Modifier.width(88.dp).fillMaxHeight().background(MaterialTheme.colorScheme.surfaceContainer).padding(vertical = Space.l, horizontal = Space.s),
  Arrangement.spacedBy(Space.xs),
  Alignment.CenterHorizontally,
) {
  Mark()
  Spacer(Modifier.height(Space.m))
  places().forEach { place ->
    val chosen = place.holds(pages.current)
    Column(
      Modifier.fillMaxWidth().clip(MaterialTheme.shapes.medium)
        .background(if (chosen) MaterialTheme.colorScheme.secondaryContainer else Color.Transparent)
        .selectable(chosen, role = Role.Tab) { pages.start(place.route) }.padding(vertical = 10.dp, horizontal = 2.dp),
      Arrangement.spacedBy(Space.xs),
      Alignment.CenterHorizontally,
    ) {
      Icon(if (chosen) place.chosen else place.icon, null)
      Word(place.name, MaterialTheme.typography.labelSmall)
    }
  }
  Spacer(Modifier.weight(1f))
  val health = LocalSession.current.health
  Column(
    Modifier.fillMaxWidth().clip(MaterialTheme.shapes.medium).clickable(onClick = onMonitoring).padding(vertical = Space.m, horizontal = 2.dp),
    Arrangement.spacedBy(6.dp),
    Alignment.CenterHorizontally,
  ) {
    Dot(health.tone)
    Text(health.title, textAlign = TextAlign.Center, maxLines = 2, overflow = TextOverflow.Ellipsis, style = MaterialTheme.typography.labelSmall)
  }
}

/** Icons with a word beside them, and how it goes in full. */
@Composable
private fun Side(pages: Pages, onMonitoring: () -> Unit) = Column(
  Modifier.width(256.dp).fillMaxHeight().background(MaterialTheme.colorScheme.surfaceContainer).padding(Space.m),
  Arrangement.spacedBy(2.dp),
) {
  Row(Modifier.padding(horizontal = Space.s, vertical = Space.m), Arrangement.spacedBy(Space.m), Alignment.CenterVertically) {
    Mark()
    Text("AI Detector", style = MaterialTheme.typography.titleMedium)
  }
  Spacer(Modifier.height(Space.xs))
  places().forEach { place ->
    val chosen = place.holds(pages.current)
    Row(
      Modifier.fillMaxWidth().clip(MaterialTheme.shapes.medium)
        .background(if (chosen) MaterialTheme.colorScheme.secondaryContainer else Color.Transparent)
        .selectable(chosen, role = Role.Tab) { pages.start(place.route) }.padding(horizontal = Space.m, vertical = Space.m),
      Arrangement.spacedBy(Space.m),
      Alignment.CenterVertically,
    ) {
      Icon(if (chosen) place.chosen else place.icon, null, tint = if (chosen) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant)
      Text(place.name, maxLines = 1, overflow = TextOverflow.Ellipsis, style = MaterialTheme.typography.labelLarge)
    }
  }
  Spacer(Modifier.weight(1f))
  val health = LocalSession.current.health
  Row(
    Modifier.fillMaxWidth().clip(MaterialTheme.shapes.large).background(MaterialTheme.colorScheme.surfaceContainerLow)
      .border(1.dp, MaterialTheme.colorScheme.outlineVariant, MaterialTheme.shapes.large)
      .clickable(onClick = onMonitoring).padding(Space.m),
    Arrangement.spacedBy(Space.m),
  ) {
    Dot(health.tone, Modifier.padding(top = 5.dp))
    Column(Modifier.weight(1f)) {
      Text(health.title, style = MaterialTheme.typography.labelLarge)
      Text(health.detail, maxLines = 2, overflow = TextOverflow.Ellipsis, color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall)
    }
  }
}
