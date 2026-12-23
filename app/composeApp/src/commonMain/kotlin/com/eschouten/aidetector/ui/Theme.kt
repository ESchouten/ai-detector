package com.eschouten.aidetector.ui

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.ColorScheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

// A farm's colours: grass green for what goes well, a warm amber for what asks attention.
private val Light: ColorScheme = lightColorScheme(
  primary = Color(0xFF2E6B30),
  onPrimary = Color.White,
  primaryContainer = Color(0xFFB1F1A8),
  onPrimaryContainer = Color(0xFF002204),
  secondary = Color(0xFF53634F),
  secondaryContainer = Color(0xFFD6E8CE),
  onSecondaryContainer = Color(0xFF111F0F),
  tertiary = Color(0xFF7A5900),
  tertiaryContainer = Color(0xFFFFDEA6),
  onTertiaryContainer = Color(0xFF261900),
  error = Color(0xFFBA1A1A),
  errorContainer = Color(0xFFFFDAD6),
  background = Color(0xFFF8FAF0),
  surface = Color(0xFFF8FAF0),
  surfaceVariant = Color(0xFFDEE5D8),
  surfaceContainerLowest = Color.White,
  surfaceContainerLow = Color(0xFFF2F5EA),
  surfaceContainer = Color(0xFFECEFE4),
  surfaceContainerHigh = Color(0xFFE7E9DF),
  surfaceContainerHighest = Color(0xFFE1E4D9),
)

private val Dark: ColorScheme = darkColorScheme(
  primary = Color(0xFF96D58E),
  onPrimary = Color(0xFF00390A),
  primaryContainer = Color(0xFF14521B),
  onPrimaryContainer = Color(0xFFB1F1A8),
  secondary = Color(0xFFBACCB3),
  secondaryContainer = Color(0xFF3C4B39),
  onSecondaryContainer = Color(0xFFD6E8CE),
  tertiary = Color(0xFFF5BF48),
  tertiaryContainer = Color(0xFF5C4200),
  onTertiaryContainer = Color(0xFFFFDEA6),
  background = Color(0xFF10140F),
  surface = Color(0xFF10140F),
  surfaceVariant = Color(0xFF424940),
  surfaceContainerLowest = Color(0xFF0B0F0A),
  surfaceContainerLow = Color(0xFF181D17),
  surfaceContainer = Color(0xFF1C211B),
  surfaceContainerHigh = Color(0xFF272B25),
  surfaceContainerHighest = Color(0xFF31362F),
)

@Composable
fun AppTheme(content: @Composable () -> Unit) {
  MaterialTheme(colorScheme = if (isSystemInDarkTheme()) Dark else Light, typography = Typography(), content = content)
}
