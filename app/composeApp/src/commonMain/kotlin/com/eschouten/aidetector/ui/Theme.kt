// The look: black on white, with the yellow of an ear tag for who it is about and when it is best
// done. Red is only for what happens now. A colour never says something alone: a word or an icon
// says it too.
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
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp
import com.eschouten.aidetector.resources.Res
import com.eschouten.aidetector.resources.sofia_bold
import com.eschouten.aidetector.resources.sofia_condensed
import com.eschouten.aidetector.resources.sofia_regular
import com.eschouten.aidetector.resources.sofia_semibold
import org.jetbrains.compose.resources.Font

/** How something goes. */
enum class Tone { Good, Warning, Bad, Quiet }

/** A colour for a word or an icon, and one to lay behind it. */
@Immutable
data class Shade(val ink: Color, val soft: Color)

@Immutable
private data class Shades(val good: Shade, val warning: Shade, val bad: Shade, val quiet: Shade)

private val lightShades = Shades(
  good = Shade(Color(0xFF23784F), Color(0xFFE0F2E7)),
  warning = Shade(Color(0xFF7A5200), Color(0xFFFFF0C2)),
  bad = Shade(Color(0xFFB52813), Color(0xFFFCE6E1)),
  quiet = Shade(Color(0xFF5E5D57), Color(0xFFF7F6F2)),
)
private val darkShades = Shades(
  good = Shade(Color(0xFF82D6A7), Color(0xFF17382A)),
  warning = Shade(Color(0xFFFFD35C), Color(0xFF3A2E0C)),
  bad = Shade(Color(0xFFFFAC9E), Color(0xFF481A13)),
  quiet = Shade(Color(0xFFC0BEB4), Color(0xFF1C1C19)),
)
private val LocalShades = staticCompositionLocalOf { lightShades }

val Tone.shade: Shade
  @Composable @ReadOnlyComposable get() = when (this) {
    Tone.Good -> LocalShades.current.good
    Tone.Warning -> LocalShades.current.warning
    Tone.Bad -> LocalShades.current.bad
    Tone.Quiet -> LocalShades.current.quiet
  }

/** An ear tag, and what lies on a picture, are the same in the light and the dark. */
object Fixed {
  val yellow = Color(0xFFFFC400)
  val ink = Color(0xFF141412)

  /** Of something that needs somebody now, and of a picture that is live. */
  val now = Color(0xFFD8321A)
  val live = Color(0xFFFF5A3C)

  /** Around what a detector found. */
  val box = Color(0xFFE46826)
  val empty = Color(0xFF1C1C19)
  val quiet = Color(0xFFA9A79E)
}

private val light = lightColorScheme(
  primary = Fixed.ink,
  onPrimary = Color.White,
  primaryContainer = Fixed.yellow,
  onPrimaryContainer = Fixed.ink,
  secondary = Color(0xFF5E5D57),
  onSecondary = Color.White,
  secondaryContainer = Color(0xFFF0EFEA),
  onSecondaryContainer = Fixed.ink,
  tertiary = Color(0xFF1F5FE0),
  background = Color.White,
  onBackground = Fixed.ink,
  surface = Color.White,
  onSurface = Fixed.ink,
  onSurfaceVariant = Color(0xFF5E5D57),
  surfaceTint = Color.White,
  surfaceContainerLowest = Color.White,
  surfaceContainerLow = Color.White,
  surfaceContainer = Color.White,
  surfaceContainerHigh = Color(0xFFF7F6F2),
  surfaceContainerHighest = Color(0xFFECEBE5),
  outline = Color(0xFF8C8A82),
  outlineVariant = Color(0xFFE6E5E0),
  error = Color(0xFFB52813),
  errorContainer = Color(0xFFFCE6E1),
  onErrorContainer = Color(0xFF5A130A),
  inverseSurface = Fixed.ink,
  inverseOnSurface = Color(0xFFF6F5F0),
)

private val dark = darkColorScheme(
  primary = Color(0xFFF6F5F0),
  onPrimary = Fixed.ink,
  primaryContainer = Fixed.yellow,
  onPrimaryContainer = Fixed.ink,
  secondary = Color(0xFFC0BEB4),
  onSecondary = Fixed.ink,
  secondaryContainer = Color(0xFF2A2A26),
  onSecondaryContainer = Color(0xFFF6F5F0),
  tertiary = Color(0xFF8FB2FF),
  background = Color(0xFF0E0E0C),
  onBackground = Color(0xFFF6F5F0),
  surface = Color(0xFF0E0E0C),
  onSurface = Color(0xFFF6F5F0),
  onSurfaceVariant = Color(0xFFC0BEB4),
  surfaceTint = Color(0xFF0E0E0C),
  surfaceContainerLowest = Color(0xFF0E0E0C),
  surfaceContainerLow = Color(0xFF0E0E0C),
  surfaceContainer = Color(0xFF141412),
  surfaceContainerHigh = Color(0xFF1C1C19),
  surfaceContainerHighest = Color(0xFF33332E),
  outline = Color(0xFF8C8A82),
  outlineVariant = Color(0xFF2F2F2A),
  error = Color(0xFFFFAC9E),
  errorContainer = Color(0xFF481A13),
  onErrorContainer = Color(0xFFFFDAD4),
  inverseSurface = Color(0xFFF6F5F0),
  inverseOnSurface = Fixed.ink,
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
  extraSmall = RoundedCornerShape(10.dp),
  small = RoundedCornerShape(14.dp),
  medium = RoundedCornerShape(16.dp),
  large = RoundedCornerShape(22.dp),
  extraLarge = RoundedCornerShape(26.dp),
)

/** Of numbers and headings. */
val condensed: FontFamily @Composable get() = FontFamily(Font(Res.font.sofia_condensed, FontWeight.ExtraBold))

@Composable
private fun typography(): Typography {
  val sofia = FontFamily(
    Font(Res.font.sofia_regular, FontWeight.Normal),
    Font(Res.font.sofia_semibold, FontWeight.SemiBold),
    Font(Res.font.sofia_bold, FontWeight.Bold),
  )
  val narrow = condensed
  fun text(size: Int, line: Int, weight: FontWeight = FontWeight.Normal) =
    TextStyle(fontFamily = sofia, fontWeight = weight, fontSize = size.sp, lineHeight = line.sp)
  fun heading(size: Int, line: Int) =
    TextStyle(fontFamily = narrow, fontWeight = FontWeight.ExtraBold, fontSize = size.sp, lineHeight = line.sp, letterSpacing = (-0.01).em)
  return Typography(
    displayLarge = heading(68, 68),
    displayMedium = heading(52, 52),
    displaySmall = heading(44, 46),
    headlineLarge = heading(46, 46),
    headlineMedium = heading(32, 33),
    headlineSmall = heading(26, 28),
    titleLarge = heading(26, 28),
    titleMedium = text(17, 23, FontWeight.Bold),
    titleSmall = text(17, 23, FontWeight.Bold),
    bodyLarge = text(17, 24),
    bodyMedium = text(17, 24),
    bodySmall = text(15, 20),
    labelLarge = text(17, 22, FontWeight.Bold),
    labelMedium = text(15, 20, FontWeight.SemiBold),
    labelSmall = text(14, 18, FontWeight.SemiBold),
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
