// Pictures and clips that the server keeps.
package com.eschouten.aidetector.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import coil3.ImageLoader
import coil3.PlatformContext
import coil3.compose.AsyncImage
import coil3.network.ktor3.KtorNetworkFetcherFactory
import coil3.request.crossfade
import com.eschouten.aidetector.api.Api

/** Gets pictures as the rest of the app does, with the key of this device. The computer that they
 *  are on [keeps] no copy of them. */
fun imageLoader(context: PlatformContext, api: Api, keeps: Boolean): ImageLoader = ImageLoader.Builder(context)
  .components { add(KtorNetworkFetcherFactory(httpClient = { api.http })) }
  .crossfade(true)
  .apply { if (!keeps) diskCache(null) }
  .build()

val LocalImages = staticCompositionLocalOf<ImageLoader> { error("No installation is open") }

@Composable
fun Picture(
  url: String?,
  description: String?,
  modifier: Modifier = Modifier,
  scale: ContentScale = ContentScale.Crop,
  onSize: (Size) -> Unit = {},
  over: @Composable () -> Unit = {},
) = Box(modifier.background(Fixed.empty), Alignment.Center) {
  var failed by remember(url) { mutableStateOf(url == null) }
  if (failed) Icon(Icons.Offline, description, tint = Fixed.quiet)
  else AsyncImage(
    url, description, LocalImages.current, Modifier.fillMaxSize(), contentScale = scale, filterQuality = FilterQuality.Medium,
    onSuccess = { onSize(it.painter.intrinsicSize) },
    onError = { failed = true },
  )
  over()
}

/** A few words on a picture, with a dot that is red while it is live. */
@Composable
fun Sign(text: String, modifier: Modifier = Modifier, icon: ImageVector? = null, live: Boolean? = null) = Row(
  modifier.background(Fixed.ink.copy(alpha = 0.82f), CircleShape).padding(horizontal = 11.dp, vertical = 5.dp),
  Arrangement.spacedBy(7.dp),
  Alignment.CenterVertically,
) {
  if (live != null) Box(Modifier.size(9.dp).background(if (live) Fixed.live else Color.White, CircleShape))
  if (icon != null) Icon(icon, null, Modifier.size(16.dp), Color.White)
  Text(text, color = Color.White, maxLines = 1, overflow = TextOverflow.Ellipsis, style = MaterialTheme.typography.labelMedium)
}
