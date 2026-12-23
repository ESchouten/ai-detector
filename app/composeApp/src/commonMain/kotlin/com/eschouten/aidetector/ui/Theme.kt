// The look. Pictures of the cameras are what people come for, so around them everything is quiet:
// neutral surfaces with a touch of the brand's green, which itself is for what one can do next. A
// colour never says something alone: a word or an icon says it too.
package com.eschouten.aidetector.ui

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.MutableState
import androidx.compose.runtime.ReadOnlyComposable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.eschouten.aidetector.resources.Res
import com.eschouten.aidetector.resources.inter_medium
import com.eschouten.aidetector.resources.inter_regular
import com.eschouten.aidetector.resources.inter_semibold
import org.jetbrains.compose.resources.Font

/** How something goes. */
enum class Tone { Good, Warning, Bad, Quiet }

/** A colour for a word or an icon, and one to lay behind it. */
@Immutable
data class Shade(val ink: Color, val soft: Color)

@Immutable
private data class Shades(val good: Shade, val warning: Shade, val bad: Shade, val quiet: Shade)

private val lightShades = Shades(
  good = Shade(Color(0xFF23784F), Color(0xFFDDF1E5)),
  warning = Shade(Color(0xFF8A5A00), Color(0xFFFDEFCF)),
  bad = Shade(Color(0xFFB3301F), Color(0xFFFBE5E1)),
  quiet = Shade(Color(0xFF626B64), Color(0xFFE9EDE8)),
)
private val darkShades = Shades(
  good = Shade(Color(0xFF82D6A7), Color(0xFF17382A)),
  warning = Shade(Color(0xFFF4C36A), Color(0xFF3B2D0E)),
  bad = Shade(Color(0xFFFFAC9E), Color(0xFF481A13)),
  quiet = Shade(Color(0xFFA3ADA6), Color(0xFF272E2A)),
)
private val LocalShades = staticCompositionLocalOf { lightShades }

val Tone.shade: Shade
  @Composable @ReadOnlyComposable get() = when (this) {
    Tone.Good -> LocalShades.current.good
    Tone.Warning -> LocalShades.current.warning
    Tone.Bad -> LocalShades.current.bad
    Tone.Quiet -> LocalShades.current.quiet
  }

/** What lies on a picture is the same in the light and the dark. */
object OnPicture {
  val box = Color(0xFFE46826)
  val ink = Color(0xFF171717)
  val sure = Color(0xFF155DFC)
  val guess = Color(0xFFFFB900)
  val empty = Color(0xFF161A18)
  val quiet = Color(0xFF9DA8A1)
}

private val light = lightColorScheme(
  primary = Color(0xFF2F6B4F),
  onPrimary = Color.White,
  primaryContainer = Color(0xFFD5EADD),
  onPrimaryContainer = Color(0xFF0B3521),
  secondary = Color(0xFF4F6357),
  onSecondary = Color.White,
  secondaryContainer = Color(0xFFDCE8DF),
  onSecondaryContainer = Color(0xFF14271C),
  tertiary = Color(0xFF155DFC),
  background = Color(0xFFF5F7F4),
  onBackground = Color(0xFF181D1A),
  surface = Color(0xFFF5F7F4),
  onSurface = Color(0xFF181D1A),
  onSurfaceVariant = Color(0xFF5A645D),
  surfaceContainerLowest = Color.White,
  surfaceContainerLow = Color.White,
  surfaceContainer = Color(0xFFEDF0EC),
  surfaceContainerHigh = Color(0xFFE6EAE5),
  surfaceContainerHighest = Color(0xFFDFE4DE),
  outline = Color(0xFF87918A),
  outlineVariant = Color(0xFFDDE2DC),
  error = Color(0xFFB3301F),
  errorContainer = Color(0xFFFBE5E1),
  onErrorContainer = Color(0xFF5A130A),
  inverseSurface = Color(0xFF252B27),
  inverseOnSurface = Color(0xFFF0F3EF),
)

private val dark = darkColorScheme(
  primary = Color(0xFF86D0A9),
  onPrimary = Color(0xFF07301E),
  primaryContainer = Color(0xFF1D4A35),
  onPrimaryContainer = Color(0xFFC5EDD6),
  secondary = Color(0xFFB3C7BA),
  onSecondary = Color(0xFF1F3227),
  secondaryContainer = Color(0xFF2A3A31),
  onSecondaryContainer = Color(0xFFD5E6DB),
  tertiary = Color(0xFF8FB2FF),
  background = Color(0xFF0F1311),
  onBackground = Color(0xFFE6EBE7),
  surface = Color(0xFF0F1311),
  onSurface = Color(0xFFE6EBE7),
  onSurfaceVariant = Color(0xFFA3ADA6),
  surfaceContainerLowest = Color(0xFF0B0E0C),
  surfaceContainerLow = Color(0xFF181D1A),
  surfaceContainer = Color(0xFF1D2320),
  surfaceContainerHigh = Color(0xFF252C28),
  surfaceContainerHighest = Color(0xFF2F3732),
  outline = Color(0xFF7D8881),
  outlineVariant = Color(0xFF2C3430),
  error = Color(0xFFFFAC9E),
  errorContainer = Color(0xFF481A13),
  onErrorContainer = Color(0xFFFFDAD4),
  inverseSurface = Color(0xFFE6EBE7),
  inverseOnSurface = Color(0xFF252B27),
)

/** Distances, all multiples of four. */
object Space {
  val xs = 4.dp
  val s = 8.dp
  val m = 12.dp
  val l = 16.dp
  val xl = 24.dp
  val xxl = 40.dp
}

private val shapes = Shapes(
  extraSmall = RoundedCornerShape(8.dp),
  small = RoundedCornerShape(10.dp),
  medium = RoundedCornerShape(14.dp),
  large = RoundedCornerShape(18.dp),
  extraLarge = RoundedCornerShape(26.dp),
)

@Composable
private fun typography(): Typography {
  val inter = FontFamily(
    Font(Res.font.inter_regular, FontWeight.Normal),
    Font(Res.font.inter_medium, FontWeight.Medium),
    Font(Res.font.inter_semibold, FontWeight.SemiBold),
  )
  fun style(size: Int, line: Int, weight: FontWeight = FontWeight.Normal, spacing: Double = 0.0) =
    TextStyle(fontFamily = inter, fontWeight = weight, fontSize = size.sp, lineHeight = line.sp, letterSpacing = spacing.sp)
  return Typography(
    displaySmall = style(34, 42, FontWeight.SemiBold, -0.8),
    headlineLarge = style(30, 38, FontWeight.SemiBold, -0.6),
    headlineMedium = style(26, 32, FontWeight.SemiBold, -0.5),
    headlineSmall = style(22, 28, FontWeight.SemiBold, -0.3),
    titleLarge = style(19, 26, FontWeight.SemiBold, -0.2),
    titleMedium = style(16, 22, FontWeight.SemiBold, -0.1),
    titleSmall = style(14, 20, FontWeight.SemiBold),
    bodyLarge = style(16, 24),
    bodyMedium = style(15, 22),
    bodySmall = style(13, 18),
    labelLarge = style(15, 20, FontWeight.Medium),
    labelMedium = style(13, 18, FontWeight.Medium),
    labelSmall = style(12, 16, FontWeight.Medium),
  )
}

/** For numbers under each other, or that change in their place. */
val TextStyle.even get() = copy(fontFeatureSettings = "tnum")

/** Light or dark: as the rest of the device, unless a person wants it otherwise. */
enum class Look { Device, Light, Dark }

/** The one that was chosen on this device. */
val Platform.look: Look get() = Look.entries.find { it.name == kept("look") } ?: Look.Device

val LocalLook = staticCompositionLocalOf<MutableState<Look>> { error("No theme") }

@Composable
fun Theme(look: Look = Look.Device, content: @Composable () -> Unit) {
  val isDark = if (look == Look.Device) isSystemInDarkTheme() else look == Look.Dark
  val colors = if (isDark) dark else light
  CompositionLocalProvider(LocalShades provides if (isDark) darkShades else lightShades, LocalContentColor provides colors.onBackground) {
    MaterialTheme(colors, shapes, typography(), content)
  }
}
