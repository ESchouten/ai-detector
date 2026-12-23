package com.eschouten.aidetector.ui

import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.ErrorOutline
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.api.Api
import com.eschouten.aidetector.api.ApiProblem
import com.eschouten.aidetector.app.Session
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.launch
import org.jetbrains.compose.resources.decodeToImageBitmap

val LocalSession = staticCompositionLocalOf<Session> { error("No session") }

/** The API of the session the composition shows. */
val api: Api @Composable get() = LocalSession.current.api

/** What a screen loads from the server: again when [reload] is called or a key changes. */
@Stable
class Load<T>(private val scope: CoroutineScope, private val load: suspend () -> T) {
  var value by mutableStateOf<T?>(null)
    private set
  var problem by mutableStateOf<ApiProblem?>(null)
    private set
  var loading by mutableStateOf(true)
    private set
  /** Whether it loaded once: [value] is what the server said, also when that is null. */
  var loaded by mutableStateOf(false)
    private set
  internal var round by mutableIntStateOf(0)

  fun reload() { round++ }

  internal suspend fun run() {
    loading = true
    try {
      value = load()
      loaded = true
      problem = null
    } catch (failure: ApiProblem) {
      problem = failure
    } finally {
      loading = false
    }
  }

  /** Sets what is shown before the server answers, such as after a change made here. */
  fun show(changed: T) { value = changed }
}

/** Loads with the session's API as `this`: `rememberLoad { kinds() }`. */
@Composable
fun <T> rememberLoad(vararg keys: Any?, load: suspend Api.() -> T): Load<T> {
  val scope = rememberCoroutineScope()
  val api = LocalSession.current.api
  val loaded = remember(api, *keys) { Load(scope) { api.load() } }
  LaunchedEffect(loaded, loaded.round) { loaded.run() }
  return loaded
}

/** One thing a person does that the server may refuse: busy while it goes, its problem after. */
@Stable
class Attempt(private val scope: CoroutineScope, private val session: Session) {
  var busy by mutableStateOf(false)
    private set
  var problem by mutableStateOf<ApiProblem?>(null)

  /** Does [block]; the session reads the settings again after it unless [refresh] is false. */
  fun run(refresh: Boolean = true, block: suspend () -> Unit) {
    if (busy) return
    busy = true
    problem = null
    scope.launch {
      try {
        block()
        // In the session's scope: what the block did may close the screen, and this with it.
        if (refresh) session.launch { session.refresh() }.join()
      } catch (failure: ApiProblem) {
        problem = failure
      } finally {
        busy = false
      }
    }
  }
}

@Composable
fun rememberAttempt(): Attempt {
  val scope = rememberCoroutineScope()
  val session = LocalSession.current
  return remember(session) { Attempt(scope, session) }
}

/** A problem the server gave, in words; nothing without one. */
@Composable
fun ProblemNote(problem: ApiProblem?, modifier: Modifier = Modifier) {
  if (problem == null) return
  Note(problemText(problem), modifier, warning = true)
}

/** A short text set apart, as a hint or, with [warning], what needs attention. */
@Composable
fun Note(text: String, modifier: Modifier = Modifier, warning: Boolean = false) {
  val colors = MaterialTheme.colorScheme
  Row(
    modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp))
      .background(if (warning) colors.errorContainer else colors.secondaryContainer).padding(12.dp),
    horizontalArrangement = Arrangement.spacedBy(10.dp),
    verticalAlignment = Alignment.CenterVertically,
  ) {
    if (warning) Icon(Icons.Default.ErrorOutline, null, tint = colors.onErrorContainer)
    Text(text, color = if (warning) colors.onErrorContainer else colors.onSecondaryContainer,
      style = MaterialTheme.typography.bodyMedium)
  }
}

/** A screen of its own: a title with a way back, and what is on it, scrolling, at a width that reads well. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun Page(
  title: String,
  back: (() -> Unit)? = null,
  actions: @Composable RowScope.() -> Unit = {},
  scroll: Boolean = true,
  content: @Composable ColumnScope.() -> Unit,
) {
  Column(Modifier.fillMaxSize()) {
    TopAppBar(
      title = { Text(title) },
      navigationIcon = {
        if (back != null) IconButton(onClick = back) {
          Icon(Icons.AutoMirrored.Filled.ArrowBack, w("common.back", "Back"))
        }
      },
      actions = actions,
    )
    Box(Modifier.fillMaxSize(), contentAlignment = Alignment.TopCenter) {
      Column(
        Modifier.widthIn(max = 880.dp).fillMaxWidth()
          .let { if (scroll) it.verticalScroll(rememberScrollState()) else it }
          .padding(horizontal = 16.dp, vertical = 8.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
        content = content,
      )
    }
  }
}

/** A group of what belongs together on a page. */
@Composable
fun Section(title: String? = null, modifier: Modifier = Modifier, content: @Composable ColumnScope.() -> Unit) {
  Card(
    modifier.fillMaxWidth(),
    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLow),
  ) {
    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
      if (title != null) Text(title, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
      content()
    }
  }
}

@Composable
fun Busy(modifier: Modifier = Modifier) {
  Box(modifier.fillMaxWidth().padding(24.dp), contentAlignment = Alignment.Center) { CircularProgressIndicator() }
}

/** What a load shows: busy at first, its problem, or what it loaded. */
@Composable
fun <T> Loaded(load: Load<T>, content: @Composable (T) -> Unit) {
  when {
    load.loaded -> @Suppress("UNCHECKED_CAST") content(load.value as T)
    load.problem != null -> ProblemNote(load.problem)
    else -> Busy()
  }
}

private val decoded = LinkedHashMap<String, ImageBitmap>()

/** A JPEG picture as it came. */
@Composable
fun JpegImage(jpeg: ByteArray, description: String?, modifier: Modifier = Modifier, scale: ContentScale = ContentScale.Fit) {
  val bitmap = remember(jpeg) { runCatching { jpeg.decodeToImageBitmap() }.getOrNull() }
  if (bitmap != null) Image(bitmap, description, modifier, contentScale = scale)
  else Surface(modifier, color = MaterialTheme.colorScheme.surfaceVariant) {}
}

/** A picture of the server's, by its address, once it came; the last ones stay in memory. */
@Composable
fun rememberRemoteBitmap(url: String): ImageBitmap? {
  val session = LocalSession.current
  var bitmap by remember(url) { mutableStateOf(decoded[url]) }
  LaunchedEffect(url) {
    if (bitmap != null) return@LaunchedEffect
    val bytes = try {
      session.api.bytes(url.substringAfter("/api/v1"))
    } catch (_: ApiProblem) {
      return@LaunchedEffect
    }
    bitmap = runCatching { bytes.decodeToImageBitmap() }.getOrNull()?.also {
      decoded[url] = it
      while (decoded.size > 200) decoded.remove(decoded.keys.first())
    }
  }
  return bitmap
}

/** A picture of the server's, by its address. */
@Composable
fun RemoteImage(url: String, description: String?, modifier: Modifier = Modifier, scale: ContentScale = ContentScale.Fit) {
  val shown = rememberRemoteBitmap(url)
  if (shown != null) Image(shown, description, modifier, contentScale = scale)
  else Box(modifier.background(MaterialTheme.colorScheme.surfaceVariant))
}

@Composable
fun Gap(size: Int = 8) = Spacer(Modifier.size(size.dp))

/** Padding for the content of a list that scrolls under a page's top bar. */
val ListPadding = PaddingValues(start = 16.dp, end = 16.dp, top = 8.dp, bottom = 96.dp)
