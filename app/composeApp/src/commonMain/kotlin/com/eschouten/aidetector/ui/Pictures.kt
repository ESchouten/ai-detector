// Pictures and clips that the server keeps.
package com.eschouten.aidetector.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.Icon
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.layout.ContentScale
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
) = Box(modifier.background(OnPicture.empty), Alignment.Center) {
  var failed by remember(url) { mutableStateOf(url == null) }
  if (failed) Icon(Icons.Offline, description, tint = OnPicture.quiet)
  else AsyncImage(
    url, description, LocalImages.current, Modifier.fillMaxSize(), contentScale = scale,
    onSuccess = { onSize(it.painter.intrinsicSize) },
    onError = { failed = true },
  )
  over()
}
