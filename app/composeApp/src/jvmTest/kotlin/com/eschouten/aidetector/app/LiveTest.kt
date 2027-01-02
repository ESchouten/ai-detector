package com.eschouten.aidetector.app

import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asSkiaBitmap
import androidx.compose.ui.test.ComposeUiTest
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.v2.runComposeUiTest
import io.ktor.websocket.Frame
import io.ktor.websocket.WebSocketExtension
import io.ktor.websocket.WebSocketSession
import java.awt.image.BufferedImage
import java.io.ByteArrayOutputStream
import javax.imageio.ImageIO
import kotlin.coroutines.EmptyCoroutineContext
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlinx.coroutines.channels.Channel

@OptIn(ExperimentalTestApi::class)
class LiveTest {
  /** A connection on which pictures of the barn come. */
  private class Pictures : WebSocketSession {
    fun come(width: Int) = incoming.trySend(Frame.Binary(true, "barn\n".encodeToByteArray() + png(width)))

    override val coroutineContext = EmptyCoroutineContext
    override val incoming = Channel<Frame>(Channel.UNLIMITED)
    override val outgoing = Channel<Frame>(Channel.UNLIMITED)
    override val extensions = emptyList<WebSocketExtension<*>>()
    override var masking = false
    override var maxFrameSize = Long.MAX_VALUE
    override suspend fun flush() = Unit

    @Deprecated("Use cancel() instead.")
    override fun terminate() = Unit

    private fun png(width: Int) =
      ByteArrayOutputStream().also { ImageIO.write(BufferedImage(width, 1, BufferedImage.TYPE_INT_RGB), "png", it) }.toByteArray()
  }

  private val live = Live()
  private val pictures = Pictures()
  private val shown = mutableListOf<ImageBitmap>()

  private fun ComposeUiTest.look() = setContent {
    live.Look("barn")
    live.picture("barn")?.image?.let { LaunchedEffect(it) { shown += it } }
    LaunchedEffect(Unit) { live.follow(pictures) {} }
  }

  @Test
  fun onlyTheNewestPictureShowsWhenTheyComeFasterThanThat() = runComposeUiTest {
    for (width in 1..30) pictures.come(width)
    look()
    waitUntil("one shows", 20_000) { shown.isNotEmpty() }
    waitForIdle()
    assertEquals(listOf(30), shown.map { it.width })
  }

  @Test
  fun aPictureIsGivenBackWhenTheNextOneShows() = runComposeUiTest {
    look()
    for (width in 1..3) {
      pictures.come(width)
      waitUntil("picture $width shows", 20_000) { shown.size == width }
    }
    assertEquals(listOf(true, true, false), shown.map { it.asSkiaBitmap().isClosed })
  }
}
