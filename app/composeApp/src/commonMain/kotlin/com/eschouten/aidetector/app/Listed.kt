package com.eschouten.aidetector.app

import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import com.eschouten.aidetector.api.Api
import com.eschouten.aidetector.api.Filter
import com.eschouten.aidetector.api.Problem
import com.eschouten.aidetector.api.Recording
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch

/** The recordings that a filter lets through, as far back as somebody looked. */
@Stable
class Listed(private val api: Api, private val scope: CoroutineScope, val filter: Filter) {
  /** Newest first; none before they are loaded. */
  var items by mutableStateOf<List<Recording>?>(null)
    private set

  /** How many there are, also of those that are not loaded. */
  var total by mutableStateOf(0)
    private set

  /** How many are damaged. */
  var unreadable by mutableStateOf(0)
    private set
  var problem by mutableStateOf<Problem?>(null)
    private set
  private var next: String? = null
  private var loading: Job? = null

  /** As they are now. */
  fun reload() = load(again = true)

  /** Those before the ones that are loaded. */
  fun more() {
    if (next != null && loading?.isActive != true) load(again = false)
  }

  private fun load(again: Boolean) {
    loading?.cancel()
    loading = scope.launch {
      try {
        val before = items.orEmpty()
        var loaded = if (again) emptyList() else before
        do {
          val page = api.recordings(filter, after = loaded.lastOrNull()?.id)
          loaded = loaded + page.items
          next = page.next
          total = page.total
          unreadable = page.unreadable
        } while (again && next != null && loaded.size < before.size)
        items = loaded
        problem = null
      } catch (failed: Problem) {
        problem = failed
      }
    }
  }

  /** The one that is [step] further back than this one, or nearer when that is below zero. */
  fun beside(id: String, step: Int): Recording? {
    val index = items.orEmpty().indexOfFirst { it.id == id }
    return if (index < 0) null else items?.getOrNull(index + step)
  }

  /** Shows a review at once; the list is read again when the server says that it changed. */
  fun take(reviewed: Recording) {
    items = items?.map { if (it.id == reviewed.id) reviewed else it }
  }
}
