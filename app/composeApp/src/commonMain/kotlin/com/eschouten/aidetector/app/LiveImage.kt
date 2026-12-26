package com.eschouten.aidetector.app

import androidx.compose.ui.graphics.ImageBitmap

internal expect fun decoded(jpeg: ByteArray): ImageBitmap

/** Gives back what a picture takes, which may not be drawn again. Skia keeps its pictures where the
 *  memory of the app does not count them, so those of a camera would pile up for a long time. */
internal expect fun ImageBitmap.free()
