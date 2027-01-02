// The pages, and the way between them.
package com.eschouten.aidetector

import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.listSaver
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshots.SnapshotStateList
import androidx.compose.runtime.staticCompositionLocalOf
import com.eschouten.aidetector.api.Filter
import com.eschouten.aidetector.api.json
import io.ktor.http.Parameters
import io.ktor.http.decodeURLPart
import io.ktor.http.encodeURLPathPart
import io.ktor.http.formUrlEncode
import io.ktor.http.parseQueryString
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive

/** A page, and what it is about. */
sealed interface Route {
  /** What the navigation leads to, or is opened from that. On a phone any other page lies over these. */
  sealed interface Part : Route

  /** What asks for a person. */
  data object Today : Part

  /** All the cameras, or one thing there is to see of them. */
  data class Site(val view: View? = null) : Part
  data class Recordings(val filter: Filter = Filter()) : Part

  /** Everybody with a name. */
  data object Search : Part
  data class One(val kind: String, val name: String) : Part

  /** When every camera was watched. */
  data object Days : Route
  data object Settings : Route
  data class Setting(val page: SettingsPage) : Route

  /** One of a list on a page of settings, or a new one. */
  data class Edit(val what: Editable, val id: String? = null) : Route
  data class Setup(val step: SetupStep) : Route
}

/** What there is to see of the site. */
sealed interface View {
  /** A camera as it is now. */
  data class Camera(val id: String) : View

  /** The floor from above, as it is now. */
  data object Plan : View

  /** Something that was recorded. */
  data class Moment(val recording: String) : View
}

enum class SettingsPage {
  Cameras, Detectors, Alerts, Ai, Agrigate, Devices, Language, Computer, Storage, Backup, Heartbeat, Recognising, Log, Text, About
}

/** Something that is changed on a page of its own, and the page that it is listed on. */
enum class Editable(val page: SettingsPage) {
  Camera(SettingsPage.Cameras),
  Detector(SettingsPage.Detectors),
  Phones(SettingsPage.Alerts),
  Chat(SettingsPage.Alerts),
  Alarm(SettingsPage.Alerts),
  Ai(SettingsPage.Ai),
}

enum class SetupStep { Cameras, Tasks, Alerts }

private fun part(text: String) = text.encodeURLPathPart()

/** Where a page is, for the address of a browser and to find it again later. */
fun Route.address(): String = when (this) {
  Route.Today -> "today"
  is Route.Site -> when (view) {
    null -> "live"
    is View.Camera -> "camera/${part(view.id)}"
    View.Plan -> "plan"
    is View.Moment -> "recording/${view.recording.split('/').joinToString("/", transform = ::part)}"
  }
  is Route.One -> "one/${part(kind)}/${part(name)}"
  Route.Search -> "search"
  Route.Days -> "days"
  is Route.Recordings -> {
    val asked = Parameters.build { filter.asked().forEach { (name, value) -> append(name, value) } }.formUrlEncode()
    if (asked.isEmpty()) "recordings" else "recordings?$asked"
  }
  Route.Settings -> "settings"
  is Route.Setting -> "settings/${page.name.lowercase()}"
  is Route.Edit -> "edit/${what.name.lowercase()}" + (id?.let { "/${part(it)}" } ?: "")
  is Route.Setup -> "setup/${step.name.lowercase()}"
}

/** The page at an address, if there is one. */
fun routeAt(address: String): Route? {
  val parts = address.substringBefore('?').split('/').map { it.decodeURLPart() }
  val second = parts.getOrNull(1)
  return when (parts[0]) {
    "today" -> Route.Today
    "live" -> Route.Site()
    "camera" -> second?.let { Route.Site(View.Camera(it)) }
    "plan" -> Route.Site(View.Plan)
    "recording" -> second?.let { Route.Site(View.Moment(parts.drop(1).joinToString("/"))) }
    "one" -> parts.getOrNull(2)?.let { Route.One(parts[1], it) }
    "search" -> Route.Search
    "days" -> Route.Days
    "recordings" -> {
      val asked = parseQueryString(address.substringAfter('?', "")).entries().associate { it.key to JsonPrimitive(it.value.first()) }
      runCatching { Route.Recordings(json.decodeFromJsonElement(Filter.serializer(), JsonObject(asked))) }.getOrNull()
    }
    "settings" -> if (second == null) Route.Settings else named<SettingsPage>(second)?.let(Route::Setting)
    "edit" -> named<Editable>(second)?.let { Route.Edit(it, parts.getOrNull(2)) }
    "setup" -> named<SetupStep>(second)?.let(Route::Setup)
    else -> null
  }
}

/** The page with those that one comes by to it, for an address that somebody typed. */
fun wayTo(route: Route): List<Route> = when (route) {
  is Route.Site -> when (route.view) {
    null -> emptyList()
    is View.Moment -> listOf(Route.Recordings())
    else -> listOf(Route.Site())
  }
  is Route.One -> listOf(Route.Search)
  Route.Days -> listOf(Route.Recordings())
  is Route.Setting -> listOf(Route.Settings)
  is Route.Edit -> wayTo(Route.Setting(route.what.page))
  else -> emptyList()
} + route

private inline fun <reified T : Enum<T>> named(name: String?) = enumValues<T>().find { it.name.equals(name, ignoreCase = true) }

/** Two pages of the same sort, of which one takes the place of the other. */
private fun Route.isLike(other: Route) = this::class == other::class && (this as? Route.Site)?.view?.let { it::class } == (other as? Route.Site)?.view?.let { it::class }

/** The pages that are open, each over the one it was opened from. The first is where one began. */
@Stable
class Pages(val open: SnapshotStateList<Route>) {
  val current get() = open.last()

  /** There is something on the open page that would be lost by leaving it. */
  var unsaved by mutableStateOf(false)

  /** What a person did to leave such a page, until they say whether they want to. */
  var leaving by mutableStateOf<(() -> Unit)?>(null)
    private set

  private fun leave(way: () -> Unit) = if (unsaved) leaving = way else way()

  fun answer(leave: Boolean) {
    val way = leaving
    leaving = null
    if (leave) {
      unsaved = false
      way?.invoke()
    }
  }

  /** Opens a page over this one. Each sort is there once, so going from one to the other and back does
   *  not pile them up; the one where one began has nothing over it then. */
  fun go(route: Route) = leave {
    if (route == current) return@leave
    if (route.isLike(open.first())) open.clear() else open.removeAll { it.isLike(route) || route is Route.Setting && it is Route.Edit }
    open += route
  }

  /** Begins somewhere else. */
  fun start(route: Route) = leave { put(route) }

  /** Shows another page of the same sort instead of this one. */
  fun replace(route: Route) = leave { open[open.lastIndex] = route }

  /** From where one began, back leads to what asks for a person. */
  fun back() = leave { if (open.size > 1) open.removeAt(open.lastIndex) else put(Route.Today) }

  /** Leaves a page that others can lie over. */
  fun close(route: Route) = leave { open.remove(route) }

  private fun put(route: Route) {
    open.clear()
    open += route
  }

  /** Back, after what was on the page is saved. */
  fun done() {
    unsaved = false
    back()
  }

  /** Begins anew. */
  fun reset(route: Route) {
    unsaved = false
    put(route)
  }
}

private val saver = listSaver<Pages, String>(
  save = { pages -> pages.open.map { it.address() } },
  restore = { saved -> Pages(mutableStateListOf(*saved.mapNotNull(::routeAt).toTypedArray())) },
)

@Composable
fun rememberPages(): Pages = rememberSaveable(saver = saver) { Pages(mutableStateListOf(Route.Today)) }

val LocalPages = staticCompositionLocalOf<Pages> { error("No pages") }

/** Asks before leaving this page while something on it is [changed] and not saved. */
@Composable
fun Unsaved(changed: Boolean) {
  val pages = LocalPages.current
  DisposableEffect(changed) {
    pages.unsaved = changed
    onDispose { pages.unsaved = false }
  }
}

/** Leaves this installation for another; none where the app belongs to one. */
val LocalElsewhere = staticCompositionLocalOf<(() -> Unit)?> { null }
