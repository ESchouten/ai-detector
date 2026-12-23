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
  /** One that can be gone to from anywhere. */
  sealed interface Main : Route

  /** Chosen from the list of a main page, beside which it stands where there is room. */
  sealed interface Detail : Route

  data object Live : Main

  /** When every camera was watched. */
  data object Days : Route
  data class OneCamera(val camera: String) : Route
  data class Recordings(val filter: Filter = Filter()) : Main
  data class OneRecording(val id: String) : Detail
  data class Individuals(val kind: String) : Main
  data class OneIndividual(val kind: String, val name: String) : Detail
  data object Settings : Main
  data class Setting(val page: SettingsPage) : Detail

  /** One of a list on a page of settings, or a new one. */
  data class Edit(val what: Editable, val id: String? = null) : Detail
  data class Setup(val step: SetupStep) : Route
}

enum class SettingsPage {
  Cameras, Detectors, Alerts, Ai, Recognising, Devices, Storage, Backup, Language, Heartbeat, Log, Text, Computer, About
}

/** Something that is changed on a page of its own, and the page that it is listed on. */
enum class Editable(val page: SettingsPage) {
  Camera(SettingsPage.Cameras),
  Detector(SettingsPage.Detectors),
  Chat(SettingsPage.Alerts),
  Alarm(SettingsPage.Alerts),
  Ai(SettingsPage.Ai),
}

enum class SetupStep { Cameras, Tasks, Alerts }

private fun part(text: String) = text.encodeURLPathPart()

/** Where a page is, for the address of a browser and to find it again later. */
fun Route.address(): String = when (this) {
  Route.Live -> "live"
  Route.Days -> "days"
  is Route.OneCamera -> "camera/${part(camera)}"
  is Route.Recordings -> {
    val asked = Parameters.build { filter.asked().forEach { (name, value) -> append(name, value) } }.formUrlEncode()
    if (asked.isEmpty()) "recordings" else "recordings?$asked"
  }
  is Route.OneRecording -> "recording/${id.split('/').joinToString("/", transform = ::part)}"
  is Route.Individuals -> "names/${part(kind)}"
  is Route.OneIndividual -> "names/${part(kind)}/${part(name)}"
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
    "live" -> Route.Live
    "days" -> Route.Days
    "camera" -> second?.let(Route::OneCamera)
    "recordings" -> {
      val asked = parseQueryString(address.substringAfter('?', "")).entries().associate { it.key to JsonPrimitive(it.value.first()) }
      runCatching { Route.Recordings(json.decodeFromJsonElement(Filter.serializer(), JsonObject(asked))) }.getOrNull()
    }
    "recording" -> Route.OneRecording(parts.drop(1).joinToString("/"))
    "names" -> second?.let { kind -> parts.getOrNull(2)?.let { Route.OneIndividual(kind, it) } ?: Route.Individuals(kind) }
    "settings" -> if (second == null) Route.Settings else named<SettingsPage>(second)?.let(Route::Setting)
    "edit" -> named<Editable>(second)?.let { Route.Edit(it, parts.getOrNull(2)) }
    "setup" -> named<SetupStep>(second)?.let(Route::Setup)
    else -> null
  }
}

/** The page with those that one comes by to it, for an address that somebody typed. */
fun wayTo(route: Route): List<Route> = when (route) {
  Route.Live, is Route.Setup -> listOf(route)
  is Route.OneRecording -> wayTo(Route.Recordings()) + route
  is Route.OneIndividual -> wayTo(Route.Individuals(route.kind)) + route
  is Route.Setting -> wayTo(Route.Settings) + route
  is Route.Edit -> wayTo(Route.Setting(route.what.page)) + route
  else -> listOf(Route.Live, route)
}

private inline fun <reified T : Enum<T>> named(name: String?) = enumValues<T>().find { it.name.equals(name, ignoreCase = true) }

/** The pages that are open, each over the one before it. */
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

  /** Opens a page over this one. What was chosen from a list takes the place of what was before. */
  fun go(route: Route) = leave {
    val same = current is Route.Detail && current::class == route::class && route !is Route.Edit
    if (same) open[open.lastIndex] = route else if (route != current) open += route
  }

  /** Goes to one of the main pages, from which back leads to the first. */
  fun start(route: Route) = leave {
    val first = open.first()
    open.clear()
    open += if (first is Route.Setup) Route.Live else first
    if (route != open.first()) open += route
  }

  /** Shows another page instead of this one, and of what was chosen from its list. */
  fun replace(route: Route) = leave {
    val at = open.indexOfLast { it::class == route::class }
    if (at >= 0) open.removeRange(at, open.size)
    open += route
  }

  fun back() = leave { if (open.size > 1) open.removeAt(open.lastIndex) }

  /** Back, after what was on the page is saved. */
  fun done() {
    unsaved = false
    back()
  }

  /** The page that this one was opened over. */
  fun under(route: Route): Route? = open.getOrNull(open.lastIndexOf(route) - 1)

  /** It was chosen from a list that is still under it. */
  fun hasList(route: Route): Boolean =
    route is Route.Detail && open.take(open.lastIndexOf(route)).lastOrNull { it !is Route.Detail }.let { it is Route.Main && it != Route.Live }

  /** Begins anew. */
  fun reset(route: Route) {
    unsaved = false
    open.clear()
    open += route
  }
}

private val saver = listSaver<Pages, String>(
  save = { pages -> pages.open.map { it.address() } },
  restore = { saved -> Pages(mutableStateListOf(*saved.mapNotNull(::routeAt).toTypedArray())) },
)

@Composable
fun rememberPages(): Pages = rememberSaveable(saver = saver) { Pages(mutableStateListOf(Route.Live)) }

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
