package com.eschouten.aidetector.app

import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asComposeImageBitmap
import androidx.compose.ui.graphics.asSkiaBitmap
import org.jetbrains.skia.Codec
import org.jetbrains.skia.Data
import org.jetbrains.skia.impl.use

internal actual fun decoded(jpeg: ByteArray): ImageBitmap =
  Data.makeFromBytes(jpeg).use { data -> Codec.makeFromData(data).use { it.readPixels() } }.setImmutable().asComposeImageBitmap()

internal actual fun ImageBitmap.free() = asSkiaBitmap().close()
