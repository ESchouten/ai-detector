package com.eschouten.aidetector.app

import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.decodeToImageBitmap

internal actual fun decoded(jpeg: ByteArray): ImageBitmap = jpeg.decodeToImageBitmap()

/** Android counts what its pictures take, and clears them away in time. */
internal actual fun ImageBitmap.free() = Unit
