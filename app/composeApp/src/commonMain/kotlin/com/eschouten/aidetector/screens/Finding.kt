// Looking for one of those with a name: where is 412?
package com.eschouten.aidetector.screens

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.widthIn
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalFocusManager
import com.eschouten.aidetector.LocalPages
import com.eschouten.aidetector.Route
import com.eschouten.aidetector.api.Last
import com.eschouten.aidetector.api.LiveIdentity
import com.eschouten.aidetector.api.Someone
import com.eschouten.aidetector.texts.ago
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.Group
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.Line
import com.eschouten.aidetector.ui.LivePicture
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.PageWidth
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.QuietButton
import com.eschouten.aidetector.ui.Section
import com.eschouten.aidetector.ui.Space
import com.eschouten.aidetector.ui.Tone
import kotlin.time.Clock
import kotlin.time.Duration.Companion.minutes
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.delay

/** So many others are listed whose names have what is typed in them. */
private const val OTHERS = 8

/** Who is meant by what somebody typed, and who else that may be. The whole name of one of each kind
 *  is enough, and so is a part that only one of them has. */
class Sought(everyone: List<Someone>, typed: String) {
  private val part = typed.trim()
  private val like = if (part.isEmpty()) emptyList() else everyone.filter { it.name.contains(part, ignoreCase = true) }
  val meant = like.filter { it.name.equals(part, ignoreCase = true) }.ifEmpty { like.singleOrNull()?.let(::listOf).orEmpty() }
  val others = (like - meant.toSet()).sortedByDescending { it.name.startsWith(part, ignoreCase = true) }.take(OTHERS)
}

/** Where they are who are looked for. */
@Composable
fun Found(sought: Sought, onPick: (String) -> Unit) = Column(Modifier.widthIn(max = PageWidth.media), Arrangement.spacedBy(Space.xl)) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val focus = LocalFocusManager.current
  sought.meant.forEach { one ->
    key(one.kind, one.name) {
      Section(session.snapshot.kind(one.kind).called(one.name), action = { QuietButton(t("More"), { pages.go(Route.OneIndividual(one.kind, one.name)) }) }) {
        WhereNow(one.kind, one.name, one.last)
      }
    }
  }
  if (sought.others.isNotEmpty()) Group {
    sought.others.forEach { one ->
      val last = one.last?.let { listOfNotNull(session.snapshot.cameraName(it.camera), ago(it.at)).joinToString(" · ") }
      Line(session.snapshot.kind(one.kind).called(one.name), last ?: t("Not seen recently"), onClick = {
        focus.clearFocus()
        onPick(one.name)
      })
    }
  }
  if (sought.meant.isEmpty() && sought.others.isEmpty()) Quiet(t("Nobody has this name."))
}

/** The camera that somebody is on, with a line around it in the picture, or else where and when it was
 *  [last] seen. */
@Composable
fun WhereNow(kind: String, name: String, last: Last?) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val live = session.live
  session.snapshot.cameras.filter { camera -> session.snapshot.kindsOn(camera).any { it.id == kind } }
    .forEach { key(it.id) { live.Look(it.id, frames = true, pictures = false) } }
  val seen = live.seen(kind, name)
  // It stays with one of the cameras that show it, also while a detector misses it for a moment.
  var on by remember(kind, name) { mutableStateOf<String?>(null) }
  val there = (seen.find { it.camera == on } ?: seen.firstOrNull())?.camera
  LaunchedEffect(there) {
    if (there == null) delay(5.seconds)
    on = there
  }
  val now = there ?: on
  val camera = session.snapshot.camera(now ?: last?.camera)
  val words = when {
    now != null -> t("Now on camera")
    last != null -> t("Last seen: {when}", "when" to ago(last.at))
    else -> t("Not seen recently")
  }
  var naming by remember(kind, name) { mutableStateOf<LiveIdentity?>(null) }
  Group {
    Line(
      camera?.name ?: words, words.takeIf { camera != null }, Icons.Live, if (now != null) Tone.Good else null,
      onClick = camera?.let { { pages.go(Route.OneCamera(it.id)) } },
    )
    if (camera != null && (now != null || last != null && Clock.System.now() - last.at < 1.minutes)) LivePicture(
      camera, Modifier.fillMaxWidth().clip(MaterialTheme.shapes.extraSmall).clickable(onClickLabel = t("Open")) { pages.go(Route.OneCamera(camera.id)) },
      large = true, chosen = seen.map { it.identity.sighting }.toSet(), alone = true, onSeen = { naming = it },
    )
  }
  naming?.let { NamingSheet(it.kind, it) { naming = null } }
}
