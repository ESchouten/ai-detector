package com.eschouten.aidetector.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.lazy.grid.rememberLazyGridState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Download
import androidx.compose.material.icons.automirrored.filled.Undo
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.Checkbox
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.api.ApiProblem
import com.eschouten.aidetector.api.Recording
import com.eschouten.aidetector.api.RecordingFilter
import com.eschouten.aidetector.api.Stage
import com.eschouten.aidetector.api.export
import com.eschouten.aidetector.api.recordingCategories
import com.eschouten.aidetector.api.recordingFile
import com.eschouten.aidetector.api.recordings
import com.eschouten.aidetector.api.removeRecording
import com.eschouten.aidetector.api.review
import io.github.kdroidfilter.composemediaplayer.VideoPlayerSurface
import io.github.kdroidfilter.composemediaplayer.rememberVideoPlayerState
import kotlinx.coroutines.launch

private const val PAGE = 48

/** What the detectors recorded, newest first, to look through and say right or wrong. */
@Composable
fun RecordingsScreen() {
  val navigator = LocalNavigator.current
  val platform = LocalPlatform.current
  val session = LocalSession.current
  val scope = rememberCoroutineScope()
  var filter by remember { mutableStateOf(RecordingFilter()) }
  val categories = rememberLoad { recordingCategories() }
  val items = remember(filter) { mutableStateListOf<Recording>() }
  var next by remember(filter) { mutableStateOf<Int?>(0) }
  var problem by remember { mutableStateOf<ApiProblem?>(null) }
  var loading by remember { mutableStateOf(false) }
  val grid = rememberLazyGridState()

  suspend fun more() {
    val from = next ?: return
    if (loading) return
    loading = true
    try {
      val page = session.api.recordings(filter, from, PAGE)
      items.addAll(page.items.filter { new -> items.none { it.timestamp == new.timestamp && it.category == new.category } })
      next = if (page.more) page.next else null
      problem = null
    } catch (failure: ApiProblem) {
      problem = failure
    } finally {
      loading = false
    }
  }
  LaunchedEffect(filter) { more() }
  LaunchedEffect(grid, filter) {
    snapshotFlow { grid.layoutInfo.visibleItemsInfo.lastOrNull()?.index ?: 0 }.collect { last ->
      if (last >= items.size - 8) more()
    }
  }

  Page(w("recordings.title", "Recordings"), scroll = false, actions = {
    IconButton(onClick = { scope.launch { platform.download(session.api, session.api.export(filter, false), "recordings.zip") } }) {
      Icon(Icons.Default.Download, w("recordings.download", "Download these recordings"))
    }
  }) {
    Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
      StageChip(null, filter.stage) { filter = filter.copy(stage = null) }
      Stage.entries.forEach { stage -> StageChip(stage, filter.stage) { filter = filter.copy(stage = stage) } }
      categories.value?.categories?.takeIf { it.size > 1 }?.forEach { category ->
        FilterChip(filter.category == category, { filter = filter.copy(category = category.takeIf { filter.category != it }) },
          label = { Text(categoryName(category, categories.value?.presets?.get(category))) })
      }
    }
    ProblemNote(problem)
    if (items.isEmpty() && next == null) Note(w("recordings.none", "Nothing was recorded yet. Whatever the detectors find shows here."))
    LazyVerticalGrid(GridCells.Adaptive(220.dp), Modifier.fillMaxSize(), state = grid,
      horizontalArrangement = Arrangement.spacedBy(10.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
      items(items, key = { "${it.category}/${it.timestamp}" }) { recording ->
        RecordingTile(recording) { navigator.open(Route.OneRecording(recording)) }
      }
      if (loading) item(span = { GridItemSpan(maxLineSpan) }) { Busy() }
    }
  }
}

@Composable
private fun StageChip(stage: Stage?, chosen: Stage?, choose: () -> Unit) {
  FilterChip(stage == chosen, choose, label = { Text(stage?.let { stageName(it) } ?: w("recordings.all", "All")) })
}

@Composable
fun stageName(stage: Stage): String = when (stage) {
  Stage.Approved -> w("stage.approved", "Right")
  Stage.Unvalidated -> w("stage.unvalidated", "Not checked")
  Stage.Rejected -> w("stage.rejected", "Wrong")
}

/** A recording's category, by the preset that made it where it has one. */
@Composable
fun categoryName(category: String, preset: String?): String = presetName(preset ?: category)

@Composable
private fun RecordingTile(recording: Recording, open: () -> Unit) {
  Card(Modifier.fillMaxWidth().clickable(onClick = open)) {
    Box {
      RemoteImage(api.recordingFile(recording, "best.jpg"), null, Modifier.fillMaxWidth().aspectRatio(16f / 9f), ContentScale.Crop)
      StageBadge(recording.stage, Modifier.align(Alignment.TopEnd).padding(6.dp))
    }
    Column(Modifier.padding(10.dp)) {
      Text(moment(recording.start), style = MaterialTheme.typography.titleSmall)
      val names = recording.individuals.orEmpty().mapNotNull { it.name }.distinct()
      Text(
        listOfNotNull(categoryName(recording.category, null), names.takeIf { it.isNotEmpty() }?.joinToString(", ")).joinToString(" · "),
        style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant, maxLines = 1,
      )
    }
  }
}

@Composable
private fun StageBadge(stage: Stage, modifier: Modifier = Modifier) {
  val (colour, text) = when (stage) {
    Stage.Approved -> Color(0xFF2E7D32) to stageName(stage)
    Stage.Rejected -> Color(0xFFB71C1C) to stageName(stage)
    Stage.Unvalidated -> Color(0xFF455A64) to stageName(stage)
  }
  Text(text, modifier.clip(RoundedCornerShape(6.dp)).background(colour).padding(horizontal = 6.dp, vertical = 2.dp),
    color = Color.White, style = MaterialTheme.typography.labelSmall)
}

/** One recording: its video, what was found, and right or wrong. */
@Composable
fun RecordingScreen(opened: Recording, back: () -> Unit) {
  var recording by remember { mutableStateOf(opened) }
  val attempt = rememberAttempt()
  val session = LocalSession.current
  val platform = LocalPlatform.current
  val scope = rememberCoroutineScope()
  var removing by remember { mutableStateOf(false) }
  Page(moment(recording.start), back, actions = {
    IconButton(onClick = { scope.launch { platform.download(session.api, session.api.recordingFile(recording, "video.mp4"), "${recording.timestamp}.mp4") } }) {
      Icon(Icons.Default.Download, w("recording.download", "Download the video"))
    }
    IconButton(onClick = { removing = true }) { Icon(Icons.Default.Delete, w("recording.remove", "Remove")) }
  }) {
    Video(session.api.recordingFile(recording, "video.mp4"), session.api.recordingFile(recording, "best.jpg"))
    Section {
      Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        StageBadge(recording.stage)
        Text(categoryName(recording.category, null), style = MaterialTheme.typography.titleMedium)
      }
      Text(verdict(recording), color = MaterialTheme.colorScheme.onSurfaceVariant)
      FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Button(onClick = { attempt.run(false) { recording = session.api.review(recording, true) } }, enabled = !attempt.busy && recording.stage != Stage.Approved) {
          Icon(Icons.Default.Check, null); Gap(4); Text(w("recording.right", "Right"))
        }
        OutlinedButton(onClick = { attempt.run(false) { recording = session.api.review(recording, false) } }, enabled = !attempt.busy && recording.stage != Stage.Rejected) {
          Icon(Icons.Default.Close, null); Gap(4); Text(w("recording.wrong", "Wrong"))
        }
        if (recording.review != null) TextButton(onClick = { attempt.run(false) { recording = session.api.review(recording, null) } }) {
          Icon(Icons.AutoMirrored.Filled.Undo, null); Gap(4); Text(w("recording.undo", "As the check said"))
        }
      }
      ProblemNote(attempt.problem)
    }
    val individuals = recording.individuals.orEmpty()
    if (individuals.isNotEmpty()) Section(w("recording.individuals", "Who is in it")) {
      individuals.distinctBy { it.sighting }.forEach { individual ->
        val guess = individual.candidates.firstOrNull()
        Text(individual.name ?: guess?.let { w("live.guess", "{name}?", "name" to it.name) } ?: w("recording.unknown", "Not known yet"))
      }
    }
    Section(w("recording.details", "Details")) {
      Detail(w("recording.duration", "Length"), w("recording.seconds", "{n} s", "n" to recording.duration.toInt()))
      Detail(w("recording.confidence", "Confidence"), "${(recording.confidence * 100).toInt()}%")
      Detail(w("recording.detections", "Detections"), recording.detections.toString())
      recording.validationError?.let { Detail(w("recording.check_failed", "The AI could not check it"), it) }
    }
  }
  if (removing) AlertDialog(
    onDismissRequest = { removing = false },
    title = { Text(w("recording.remove_title", "Remove this recording?")) },
    text = { Text(w("recording.remove_text", "Its video and pictures are removed from the detector's computer.")) },
    confirmButton = { Button(onClick = { attempt.run(false) { session.api.removeRecording(recording); removing = false; back() } }) { Text(w("recording.remove", "Remove")) } },
    dismissButton = { TextButton(onClick = { removing = false }) { Text(w("common.cancel", "Cancel")) } },
  )
}

@Composable
private fun verdict(recording: Recording): String = when {
  recording.review != null -> w("recording.reviewed", "You said this is {stage}.", "stage" to stageName(recording.stage).lowercase())
  recording.validated == true -> w("recording.ai_right", "The AI check says it is right.")
  recording.validated == false -> w("recording.ai_wrong", "The AI check says it is wrong.")
  else -> w("recording.not_checked", "Not checked by an AI.")
}

@Composable
fun Detail(name: String, value: String) {
  Row(Modifier.fillMaxWidth()) {
    Text(name, Modifier.weight(1f), color = MaterialTheme.colorScheme.onSurfaceVariant)
    Text(value)
  }
}

/** The video of a recording, with its picture until it plays. */
@Composable
private fun Video(url: String, picture: String) {
  val platform = LocalPlatform.current
  val session = LocalSession.current
  val player = rememberVideoPlayerState()
  var playing by remember(url) { mutableStateOf(false) }
  Box(Modifier.fillMaxWidth().aspectRatio(16f / 9f).clip(RoundedCornerShape(12.dp)).background(Color.Black)) {
    if (playing) VideoPlayerSurface(player, Modifier.fillMaxSize())
    else {
      RemoteImage(picture, null, Modifier.fillMaxSize(), ContentScale.Fit)
      Button(onClick = { playing = true }, Modifier.align(Alignment.Center)) { Text(w("recording.play", "Play")) }
    }
  }
  LaunchedEffect(playing) { if (playing) player.openUri(platform.playable(session.api, url)) }
}
