package com.eschouten.aidetector.app

import com.eschouten.aidetector.api.AccessState
import com.eschouten.aidetector.api.Api
import com.eschouten.aidetector.api.ApiProblem
import com.eschouten.aidetector.api.Camera
import com.eschouten.aidetector.api.DeviceAccess
import com.eschouten.aidetector.api.LiveEvent
import com.eschouten.aidetector.api.LiveFrame
import com.eschouten.aidetector.api.Looking
import com.eschouten.aidetector.api.RuntimeStatus
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import kotlin.time.Clock
import kotlin.time.Duration.Companion.seconds

/** A picture of a camera as it came, still to be decoded where it is drawn. */
class Picture(val jpeg: ByteArray, val at: Long)

/** One server as this device uses it: who it is there, the monitoring status, the settings as last
 *  read, and the live pictures and findings of the cameras some screen looks at. */
class Session(val api: Api, private val scope: CoroutineScope = CoroutineScope(SupervisorJob())) {
  private val _access = MutableStateFlow<AccessState?>(null)
  val access: StateFlow<AccessState?> = _access.asStateFlow()

  private val _status = MutableStateFlow<RuntimeStatus?>(null)
  /** As the live socket says, which tells at once and whenever it changes. */
  val status: StateFlow<RuntimeStatus?> = _status.asStateFlow()

  private val _settings = MutableStateFlow<JsonObject?>(null)
  /** The settings as saved, read again after every change this device makes. */
  val settings: StateFlow<JsonObject?> = _settings.asStateFlow()

  private val _settingsProblem = MutableStateFlow<ApiProblem?>(null)
  /** Why the saved settings cannot be read, which only recovering or restoring mends. */
  val settingsProblem: StateFlow<ApiProblem?> = _settingsProblem.asStateFlow()

  private val _cameras = MutableStateFlow<List<Camera>>(emptyList())
  val cameras: StateFlow<List<Camera>> = _cameras.asStateFlow()

  private val _pictures = MutableStateFlow<Map<String, Picture?>>(emptyMap())
  /** The newest picture of each camera looked at; null while it shows nothing. */
  val pictures: StateFlow<Map<String, Picture?>> = _pictures.asStateFlow()

  private val _frames = MutableStateFlow<Map<String, Map<String, LiveFrame>>>(emptyMap())
  /** Per camera, what each of its detectors found in its newest picture. */
  val frames: StateFlow<Map<String, Map<String, LiveFrame>>> = _frames.asStateFlow()

  private val _connected = MutableStateFlow(false)
  /** Whether the live socket is open: the server answers. */
  val connected: StateFlow<Boolean> = _connected.asStateFlow()

  private val looking = MutableStateFlow(Looking(emptyList(), emptyList()))
  private val watchers = mutableMapOf<Any, Looking>()
  private var live: Job? = null

  /** The language the settings have for every device, if any is set. */
  val language: String? get() = (settings.value?.get("language") as? JsonPrimitive)?.contentOrNull

  fun start() {
    scope.launch { refreshAccess() }
    live = scope.launch { followLive() }
  }

  suspend fun refreshAccess(): AccessState? {
    val access = runCatching { api.get<AccessState>("/access") }.getOrNull()
    _access.value = access
    if (access != null && access.device != DeviceAccess.Unpaired) refresh()
    return access
  }

  /** Reads the settings and cameras again, after a change or when the server came back. */
  suspend fun refresh() {
    try {
      val settings = api.get<JsonObject>("/settings")
      val cameras = api.get<List<Camera>>("/cameras")
      // Together, so that nothing sees the settings with the cameras of before.
      _cameras.value = cameras
      _settings.value = settings
      _settingsProblem.value = null
    } catch (problem: ApiProblem) {
      if (problem.code.startsWith("settings_")) _settingsProblem.value = problem
    }
  }

  private suspend fun followLive() {
    var wait = 1.seconds
    while (true) {
      try {
        api.live(looking).collect { event ->
          _connected.value = true
          wait = 1.seconds
          when (event) {
            is LiveEvent.Status -> _status.value = event.status
            is LiveEvent.Picture -> _pictures.update {
              it + (event.camera to event.jpeg?.let { jpeg -> Picture(jpeg, Clock.System.now().toEpochMilliseconds()) })
            }
            is LiveEvent.Found -> _frames.update {
              val camera = it[event.frame.camera].orEmpty()
              it + (event.frame.camera to camera + (event.frame.detector to event.frame))
            }
            is LiveEvent.Cleared -> _frames.update { it - event.camera }
          }
        }
      } catch (problem: ApiProblem) {
        if (problem.code == "pair_first") refreshAccess()
      } catch (error: Exception) {
        if (error is kotlinx.coroutines.CancellationException) throw error
      }
      if (_connected.value) {
        _connected.value = false
        // It came back, perhaps after a restart: what it has may have changed meanwhile.
        scope.launch { refreshAccess() }
      }
      delay(wait)
      wait = (wait * 2).coerceAtMost(10.seconds)
    }
  }

  /** What one screen looks at, until [unwatch]; the socket is told what all screens look at. */
  fun watch(owner: Any, pictures: Collection<String>, frames: Collection<String> = emptyList()) {
    watchers[owner] = Looking(pictures.distinct().sorted(), frames.distinct().sorted())
    tellLooking()
  }

  fun unwatch(owner: Any) {
    watchers.remove(owner)
    tellLooking()
  }

  private fun tellLooking() {
    val all = watchers.values
    val pictures = all.flatMap { it.pictures }.toSet()
    val frames = all.flatMap { it.frames }.toSet()
    looking.value = Looking(pictures.sorted(), frames.sorted())
    _pictures.update { kept -> kept.filterKeys { it in pictures } }
    _frames.update { kept -> kept.filterKeys { it in frames } }
  }

  fun launch(block: suspend CoroutineScope.() -> Unit): Job = scope.launch(block = block)

  fun close() {
    scope.cancel()
    api.close()
  }
}
