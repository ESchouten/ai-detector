package com.eschouten.aidetector.api

import kotlinx.serialization.KSerializer
import kotlinx.serialization.Serializable
import kotlinx.serialization.builtins.ListSerializer
import kotlinx.serialization.builtins.serializer
import kotlinx.serialization.descriptors.SerialDescriptor
import kotlinx.serialization.encoding.Decoder
import kotlinx.serialization.encoding.Encoder

/** A place in a picture: in fractions of it, or in pixels where that is said. */
@Serializable(PointSerializer::class)
data class Point(val x: Double, val y: Double)

/** As `[x, y]`. */
object PointSerializer : KSerializer<Point> {
  private val pair = ListSerializer(Double.serializer())
  override val descriptor = SerialDescriptor("Point", pair.descriptor)
  override fun serialize(encoder: Encoder, value: Point) = encoder.encodeSerializableValue(pair, listOf(value.x, value.y))
  override fun deserialize(decoder: Decoder): Point = decoder.decodeSerializableValue(pair).let { (x, y) -> Point(x, y) }
}
