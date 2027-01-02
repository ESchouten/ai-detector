package com.eschouten.aidetector.app

import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import com.eschouten.aidetector.api.Access
import com.eschouten.aidetector.api.Api
import com.eschouten.aidetector.api.Changed
import com.eschouten.aidetector.api.Problem
import com.eschouten.aidetector.api.Revisions
import com.eschouten.aidetector.api.RevisionsTold
import com.eschouten.aidetector.api.Snapshot
import com.eschouten.aidetector.api.Status
import com.eschouten.aidetector.api.StatusTold
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull

/** What the app knows of an installation. While it runs, that follows what the server tells. */
@Stable
class Session(val api: Api) {
  sealed interface State {
    data object Opening : State
    data object Unpaired : State

    /** The settings cannot be read, and somebody has to put them right. */
    data class Damaged(val problem: Problem) : State
    data class Unreachable(val problem: Problem) : State
    data object Open : State
  }

  var state: State by mutableStateOf(State.Opening)
    private set

  /** False once an open installation does not answer for a few seconds. */
  var reachable by mutableStateOf(true)
    private set
  private val connected = MutableStateFlow(false)

  // What an open installation has. Nothing that needs one shows before.
  private var known by mutableStateOf<Known?>(null)
  private data class Known(val access: Access, val snapshot: Snapshot, val status: Status)

  val access: Access get() = known!!.access
  val snapshot: Snapshot get() = known!!.snapshot
  val status: Status get() = known!!.status
  var revisions by mutableStateOf<Revisions?>(null)
    private set
  val live = Live()

  private val kept = mutableMapOf<String, Any>()

  /** Keeps what a page has under this name, so that it shows at once when the page opens again. */
  @Suppress("UNCHECKED_CAST")
  fun <T : Any> keep(name: String, make: () -> T): T = kept.getOrPut(name, make) as T

  private val again = Channel<Unit>(Channel.CONFLATED)

  /** Tries at once what is tried again later, as after a person paired this device. */
  fun retry() {
    if (state != State.Open) state = State.Opening
    again.trySend(Unit)
  }

  /** The answer to a change. */
  fun take(changed: Changed) {
    known = known?.copy(snapshot = changed.snapshot)
  }

  fun take(status: Status) {
    known = known?.copy(status = status)
  }

  suspend fun run() = coroutineScope {
    launch {
      connected.collectLatest { connected ->
        if (!connected) delay(3.seconds)
        reachable = connected
      }
    }
    var wait = 1.seconds
    while (true) {
      try {
        open()
        wait = 1.seconds
        follow()
      } catch (problem: Problem) {
        lost(problem)
      } finally {
        connected.value = false
      }
      withTimeoutOrNull(wait) { again.receive() }
      wait = minOf(wait * 2, 15.seconds)
    }
  }

  private suspend fun open() {
    val access = api.access()
    if (access.device == Access.Device.Unpaired) throw Problem(Problem.PAIR_FIRST)
    known = Known(access, api.snapshot(), api.status())
    state = State.Open
  }

  private fun lost(problem: Problem) {
    state = when (problem.code) {
      Problem.PAIR_FIRST -> State.Unpaired
      Problem.SETTINGS_DAMAGED, Problem.SETTINGS_MISSING -> State.Damaged(problem)
      else -> if (state == State.Open) return else State.Unreachable(problem)
    }
  }

  private suspend fun follow() = coroutineScope {
    val changes = Channel<Unit>(Channel.CONFLATED)
    val reading = launch(start = CoroutineStart.UNDISPATCHED) {
      for (change in changes) {
        known = known?.copy(snapshot = api.snapshot())
        // A person who types in a field elsewhere makes many changes in a row.
        delay(1.seconds)
      }
    }
    live.follow(api.live()) { told ->
      connected.value = true
      when (told) {
        is StatusTold -> take(told.status)
        is RevisionsTold -> {
          val before = revisions?.settings
          revisions = told.revisions
          if (before != told.revisions.settings) changes.send(Unit)
        }
      }
    }
    reading.cancel()
  }
}
