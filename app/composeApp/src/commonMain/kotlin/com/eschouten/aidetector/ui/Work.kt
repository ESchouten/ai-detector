// What a person asked for and the server is doing.
package com.eschouten.aidetector.ui

import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.Modifier
import com.eschouten.aidetector.api.Problem
import com.eschouten.aidetector.app.Session
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.texts.words
import kotlin.time.Duration
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

val LocalSession = staticCompositionLocalOf<Session> { error("No installation is open") }

/** Of the whole app, so that a change goes on when its page closes. */
val LocalScope = staticCompositionLocalOf<CoroutineScope> { error("No app") }

/** One thing at a time that a person asks for on a page. */
@Stable
class Work(private val scope: CoroutineScope) {
  var busy by mutableStateOf(false)
    private set

  /** Why it did not succeed, until it is tried again. */
  var problem by mutableStateOf<Problem?>(null)

  fun start(work: suspend () -> Unit) {
    if (busy) return
    busy = true
    problem = null
    scope.launch {
      try {
        work()
      } catch (failed: Problem) {
        problem = failed
      } finally {
        busy = false
      }
    }
  }
}

@Composable
fun rememberWork(): Work {
  val scope = LocalScope.current
  return remember { Work(scope) }
}

/** A button for something that cannot be undone, so it asks first. It stands [aside] of what one
 *  more likely wants to do on the page. */
@Composable
fun AskedButton(text: String, title: String, about: String, yes: String, work: Work, aside: Boolean = true, act: suspend () -> Unit) {
  var asking by remember { mutableStateOf(false) }
  if (aside) QuietButton(text, { asking = true }, enabled = !work.busy, tone = Tone.Bad)
  else SideButton(text, { asking = true }, busy = work.busy, tone = Tone.Bad)
  if (asking) Ask(
    title, about, yes,
    onYes = {
      asking = false
      work.start(act)
    },
    onNo = { asking = false },
  )
}

/** Something that the server is asked for. What there was stays until there is something newer. */
@Stable
class Loaded<T : Any>(private val scope: CoroutineScope, private val load: suspend () -> T) {
  var value by mutableStateOf<T?>(null)
  var problem by mutableStateOf<Problem?>(null)
    private set
  var busy by mutableStateOf(false)
    private set
  private var changed = false

  /** When this is already loading, it loads once more after that: what changes faster than it loads
   *  would never be there otherwise. */
  fun reload() {
    changed = true
    if (busy) return
    busy = true
    scope.launch {
      while (changed) {
        changed = false
        try {
          value = load()
          problem = null
        } catch (failed: Problem) {
          problem = failed
        }
      }
      busy = false
    }
  }
}

/** Loads something for a page: another when [name] is, and again when [again] changes or [every]
 *  so often, or only [once] for something that may not change under a person's eyes. */
@Composable
fun <T : Any> loaded(name: String, again: Any? = null, every: Duration? = null, once: Boolean = false, load: suspend () -> T): Loaded<T> {
  val session = LocalSession.current
  val scope = LocalScope.current
  val loaded = remember(session, name) { session.keep(name) { Loaded(scope, load) } }
  LaunchedEffect(loaded, again) { if (!once || loaded.value == null) loaded.reload() }
  if (every != null) LaunchedEffect(loaded, every) {
    while (true) {
      delay(every)
      if (!loaded.busy) loaded.reload()
    }
  }
  return loaded
}

@Composable
fun <T : Any> Loaded<T>.Show(modifier: Modifier = Modifier, content: @Composable (T) -> Unit) {
  val value = value
  val problem = problem
  when {
    value != null -> content(value)
    problem != null -> Failed(problem, ::reload, modifier)
    else -> Waiting(modifier = modifier)
  }
}

@Composable
fun Failed(problem: Problem, again: () -> Unit, modifier: Modifier = Modifier) =
  Note(words(problem), Tone.Bad, modifier) { QuietButton(t("Try again"), again, icon = Icons.Refresh) }
