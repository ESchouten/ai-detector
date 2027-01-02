package com.eschouten.aidetector.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.layout.ContentScale
import com.eschouten.aidetector.api.Problem
import com.eschouten.aidetector.texts.t
import io.github.kdroidfilter.composemediaplayer.VideoPlayerSurface
import io.github.kdroidfilter.composemediaplayer.rememberVideoPlayerState

/** A clip of the server. */
@Composable
fun Clip(url: String, poster: String?, modifier: Modifier = Modifier) {
  val platform = LocalPlatform.current
  val api = LocalSession.current.api
  Clip(url, poster, modifier) { platform.playable(api, url) }
}

/** Plays what [open] gives of a clip by itself, over and over and without sound. */
@Composable
fun Clip(clip: String, poster: String?, modifier: Modifier, open: suspend () -> String) {
  val player = rememberVideoPlayerState()
  var missing by remember(clip) { mutableStateOf(false) }
  LaunchedEffect(clip) {
    player.volume = 0f
    player.loop = true
    try {
      player.openUri(open())
    } catch (_: Problem) {
      missing = true
    }
  }
  val broken = missing || player.error != null
  Column(modifier, Arrangement.spacedBy(Space.xs)) {
    Box(large().aspectRatio(16f / 9).background(Fixed.empty)) {
      if (!broken) VideoPlayerSurface(player, Modifier.fillMaxSize(), ContentScale.Fit)
      if (broken || !player.hasMedia) Picture(poster, null, Modifier.fillMaxSize(), ContentScale.Fit)
    }
    if (broken) {
      Quiet(t("The video cannot be played here. Save it to see it in another program."), Modifier.padding(Space.xs))
    } else {
      Row(verticalAlignment = Alignment.CenterVertically) {
        if (player.isPlaying) IconAction(Icons.Pause, t("Pause"), player::pause) else IconAction(Icons.Play, t("Play"), player::play)
        Slider(
          player.sliderPos,
          {
            player.userDragging = true
            player.sliderPos = it
          },
          Modifier.weight(1f).padding(horizontal = Space.s),
          valueRange = 0f..1000f,
          onValueChangeFinished = {
            player.userDragging = false
            player.seekTo(player.sliderPos)
          },
        )
        Text("${player.positionText} / ${player.durationText}", Modifier.padding(end = Space.s), style = MaterialTheme.typography.labelSmall.even)
      }
    }
  }
}
