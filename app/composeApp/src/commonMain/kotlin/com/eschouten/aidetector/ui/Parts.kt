// What pages are made of.
package com.eschouten.aidetector.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.FlowRowScope
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.LocalMinimumInteractiveComponentSize
import androidx.compose.material3.LocalTextStyle
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.api.Problem
import com.eschouten.aidetector.texts.words
import io.github.alexzhirkevich.qrose.rememberQrCodePainter

// ---- groups and lines -------------------------------------------------------------------

/** Something apart from the rest of the page. */
@Composable
fun Card(modifier: Modifier = Modifier, onClick: (() -> Unit)? = null, content: @Composable ColumnScope.() -> Unit) {
  val color = MaterialTheme.colorScheme.surfaceContainerHigh
  val shape = MaterialTheme.shapes.large
  if (onClick == null) Surface(modifier, shape, color) { Column(content = content) }
  else Surface(onClick, modifier, shape = shape, color = color) { Column(content = content) }
}

/** What is in a card, as far from its edge as it looks well. */
@Composable
fun Inside(content: @Composable ColumnScope.() -> Unit) = Column(Modifier.fillMaxWidth().padding(Space.l), Arrangement.spacedBy(Space.m), content = content)

/** A part of a page, under a title of its own. */
@Composable
fun Section(
  title: String?,
  about: String? = null,
  modifier: Modifier = Modifier,
  action: @Composable RowScope.() -> Unit = {},
  content: @Composable ColumnScope.() -> Unit,
) = Column(modifier, Arrangement.spacedBy(Space.s)) {
  if (title != null) {
    Row(Modifier.fillMaxWidth().heightIn(min = 32.dp), verticalAlignment = Alignment.CenterVertically) {
      Text(title, Modifier.weight(1f).semantics { heading() }, style = MaterialTheme.typography.titleMedium)
      action()
    }
  }
  if (about != null) Quiet(about)
  content()
}

/** Lines that belong together. */
@Composable
fun Group(
  title: String? = null,
  about: String? = null,
  modifier: Modifier = Modifier,
  action: @Composable RowScope.() -> Unit = {},
  content: @Composable ColumnScope.() -> Unit,
) = Section(title, about, modifier, action) {
  // The colour behind the lines shows above each of them.
  Column(Modifier.background(MaterialTheme.colorScheme.outlineVariant).padding(top = 1.dp), Arrangement.spacedBy(1.dp), content = content)
}

/** One line of a group: what it is, what there is to say of it, and what can be done. The page of the
 *  [chosen] one stands beside the list. */
@Composable
fun Line(
  title: String,
  detail: String? = null,
  icon: ImageVector? = null,
  tone: Tone? = null,
  onClick: (() -> Unit)? = null,
  chosen: Boolean = false,
  trailing: @Composable RowScope.() -> Unit = { if (onClick != null) Glyph(Icons.Next) },
) = Row(
  Modifier.fillMaxWidth().background(MaterialTheme.colorScheme.background).then(if (chosen) Modifier.around(MaterialTheme.colorScheme.secondaryContainer) else Modifier)
    .then(if (onClick != null) Modifier.clickable(onClick = onClick) else Modifier)
    .heightIn(min = 64.dp).padding(vertical = Space.m),
  horizontalArrangement = Arrangement.spacedBy(Space.l),
  verticalAlignment = Alignment.CenterVertically,
) {
  if (icon != null) Glyph(icon, tone)
  Column(Modifier.weight(1f), Arrangement.spacedBy(2.dp)) {
    Text(title, style = MaterialTheme.typography.labelLarge)
    if (detail != null) Text(detail, style = MaterialTheme.typography.bodySmall, color = (tone ?: Tone.Quiet).shade.ink)
  }
  trailing()
}

/** A colour behind something that also shows a little beside it. */
private fun Modifier.around(color: Color) = drawBehind {
  val beside = 12.dp.toPx()
  drawRoundRect(color, Offset(-beside, 0f), Size(size.width + 2 * beside, size.height), CornerRadius(14.dp.toPx()))
}

/** Anything else in a group. */
@Composable
fun Block(modifier: Modifier = Modifier, content: @Composable ColumnScope.() -> Unit) = Column(
  modifier.fillMaxWidth().background(MaterialTheme.colorScheme.background).padding(vertical = Space.l),
  Arrangement.spacedBy(Space.m),
  content = content,
)

/** One of the things to do, in their order. */
@Composable
fun Step(number: Int, title: String, content: @Composable ColumnScope.() -> Unit) = Row(horizontalArrangement = Arrangement.spacedBy(Space.m)) {
  Box(Modifier.size(30.dp).clip(CircleShape).background(MaterialTheme.colorScheme.primaryContainer), Alignment.Center) {
    Text("$number", color = MaterialTheme.colorScheme.onPrimaryContainer, style = MaterialTheme.typography.labelMedium)
  }
  Column(Modifier.weight(1f).padding(top = Space.xs), Arrangement.spacedBy(Space.s)) {
    Text(title, style = MaterialTheme.typography.titleSmall)
    content()
  }
}

/** Something for the camera of a phone. It stays black on white, which is what those read. */
@Composable
fun ScanCode(text: String, description: String, modifier: Modifier = Modifier) = Image(
  rememberQrCodePainter(text), description,
  modifier.size(200.dp).clip(MaterialTheme.shapes.medium).background(Color.White).padding(Space.m),
)

/** Small things to tap, beside and close under each other. */
@Composable
fun Chips(content: @Composable FlowRowScope.() -> Unit) =
  CompositionLocalProvider(LocalMinimumInteractiveComponentSize provides 40.dp) {
    FlowRow(horizontalArrangement = Arrangement.spacedBy(Space.s), itemVerticalAlignment = Alignment.CenterVertically, content = content)
  }

/** What can be on or off, beside and under each other. */
@Composable
fun Toggles(content: @Composable FlowRowScope.() -> Unit) = FlowRow(
  horizontalArrangement = Arrangement.spacedBy(Space.s), verticalArrangement = Arrangement.spacedBy(Space.s), content = content,
)

// ---- words and signs --------------------------------------------------------------------

@Composable
fun Quiet(text: String, modifier: Modifier = Modifier, align: TextAlign? = null) = Text(
  text,
  modifier,
  color = MaterialTheme.colorScheme.onSurfaceVariant,
  textAlign = align,
  style = MaterialTheme.typography.bodyMedium,
)

/** An icon beside words that say the same, so a screen reader passes over it. */
@Composable
fun Glyph(icon: ImageVector, tone: Tone? = null, modifier: Modifier = Modifier) = Icon(
  icon,
  contentDescription = null,
  modifier = modifier.size(22.dp),
  tint = tone?.shade?.ink ?: MaterialTheme.colorScheme.onSurfaceVariant,
)

@Composable
fun Dot(color: Color, modifier: Modifier = Modifier) = Box(modifier.size(10.dp).background(color, CircleShape))

@Composable
fun Dot(tone: Tone, modifier: Modifier = Modifier) = Dot(tone.shade.ink, modifier)

/** A few words in a colour of their own. */
@Composable
fun Badge(text: String, tone: Tone, icon: ImageVector? = null) = Row(
  Modifier.clip(CircleShape).background(tone.shade.soft).padding(horizontal = 10.dp, vertical = 4.dp),
  horizontalArrangement = Arrangement.spacedBy(6.dp),
  verticalAlignment = Alignment.CenterVertically,
) {
  if (icon != null) Glyph(icon, tone, Modifier.size(15.dp))
  Text(text, color = tone.shade.ink, maxLines = 1, overflow = TextOverflow.Ellipsis, style = MaterialTheme.typography.labelMedium)
}

/** Something a person should know here, and what can be done about it. */
@Composable
fun Note(
  text: String,
  tone: Tone = Tone.Quiet,
  modifier: Modifier = Modifier,
  title: String? = null,
  actions: (@Composable RowScope.() -> Unit)? = null,
) = Row(
  modifier.fillMaxWidth().clip(MaterialTheme.shapes.medium).background(tone.shade.soft)
    .padding(Space.l).semantics { if (tone == Tone.Bad) liveRegion = LiveRegionMode.Polite },
  Arrangement.spacedBy(Space.m),
) {
  val icon = when (tone) {
    Tone.Good -> Icons.Check
    Tone.Warning -> Icons.Warning
    Tone.Bad -> Icons.Error
    Tone.Quiet -> Icons.Info
  }
  Glyph(icon, tone)
  Column(Modifier.weight(1f), Arrangement.spacedBy(Space.xs)) {
    if (title != null) Text(title, style = MaterialTheme.typography.titleSmall)
    Text(text, style = MaterialTheme.typography.bodyMedium)
    if (actions != null) FlowRow(Modifier.padding(top = Space.xs), Arrangement.spacedBy(Space.s)) { actions() }
  }
}

@Composable
fun ProblemNote(problem: Problem?, modifier: Modifier = Modifier) {
  if (problem != null) Note(words(problem), Tone.Bad, modifier)
}

/** What stands where nothing is yet. */
@Composable
fun Empty(icon: ImageVector, title: String, text: String, modifier: Modifier = Modifier, action: @Composable () -> Unit = {}) =
  Column(
    modifier.fillMaxWidth().padding(horizontal = Space.xl, vertical = 56.dp),
    Arrangement.spacedBy(Space.s),
    Alignment.CenterHorizontally,
  ) {
    Box(
      Modifier.size(64.dp).clip(CircleShape).background(MaterialTheme.colorScheme.primaryContainer),
      Alignment.Center,
    ) { Icon(icon, null, Modifier.size(30.dp), MaterialTheme.colorScheme.onPrimaryContainer) }
    Spacer(Modifier.size(Space.xs))
    Text(title, textAlign = TextAlign.Center, style = MaterialTheme.typography.titleLarge)
    Quiet(text, Modifier.widthIn(max = 440.dp), TextAlign.Center)
    Spacer(Modifier.size(Space.s))
    action()
  }

@Composable
fun Waiting(text: String? = null, modifier: Modifier = Modifier) = Column(
  modifier.fillMaxSize().padding(Space.xxl),
  Arrangement.spacedBy(Space.l, Alignment.CenterVertically),
  Alignment.CenterHorizontally,
) {
  CircularProgressIndicator(Modifier.size(32.dp), strokeWidth = 3.dp)
  if (text != null) Quiet(text, align = TextAlign.Center)
}

// ---- buttons ----------------------------------------------------------------------------

private val high = Modifier.heightIn(min = 54.dp)
private val inside = PaddingValues(horizontal = 20.dp, vertical = Space.m)

/** What a person most likely wants to do here; there is one of these on a page. */
@Composable
fun MainButton(
  text: String,
  onClick: () -> Unit,
  modifier: Modifier = Modifier,
  icon: ImageVector? = null,
  busy: Boolean = false,
  enabled: Boolean = true,
) = Button(onClick, modifier.then(high), enabled && !busy, MaterialTheme.shapes.medium, contentPadding = inside) { Label(text, icon, busy) }

@Composable
fun SideButton(
  text: String,
  onClick: () -> Unit,
  modifier: Modifier = Modifier,
  icon: ImageVector? = null,
  busy: Boolean = false,
  enabled: Boolean = true,
  tone: Tone? = null,
) = FilledTonalButton(
  onClick,
  modifier.then(high),
  enabled && !busy,
  MaterialTheme.shapes.medium,
  if (tone == null) ButtonDefaults.filledTonalButtonColors()
  else ButtonDefaults.filledTonalButtonColors(tone.shade.soft, tone.shade.ink),
  contentPadding = inside,
) { Label(text, icon, busy) }

@Composable
fun QuietButton(
  text: String,
  onClick: () -> Unit,
  modifier: Modifier = Modifier,
  icon: ImageVector? = null,
  busy: Boolean = false,
  enabled: Boolean = true,
  tone: Tone? = null,
) = OutlinedButton(
  onClick,
  modifier.heightIn(min = 44.dp),
  enabled && !busy,
  MaterialTheme.shapes.small,
  ButtonDefaults.outlinedButtonColors(contentColor = tone?.shade?.ink ?: MaterialTheme.colorScheme.onSurface),
  border = BorderStroke(1.dp, MaterialTheme.colorScheme.onSurface.copy(alpha = 0.18f)),
  contentPadding = PaddingValues(horizontal = 14.dp, vertical = Space.s),
) { Label(text, icon, busy, MaterialTheme.typography.labelMedium) }

@Composable
private fun Label(text: String, icon: ImageVector?, busy: Boolean, style: TextStyle = LocalTextStyle.current) {
  if (busy) CircularProgressIndicator(Modifier.size(18.dp), LocalContentColor.current, strokeWidth = 2.dp)
  else if (icon != null) Icon(icon, null, Modifier.size(22.dp))
  if (busy || icon != null) Spacer(Modifier.width(Space.s))
  Text(text, textAlign = TextAlign.Center, style = style)
}

/** Something that is on or off, or one of a few, beside the others. */
@Composable
fun Toggle(text: String, on: Boolean, onChange: (Boolean) -> Unit, modifier: Modifier = Modifier, enabled: Boolean = true) {
  val colors = MaterialTheme.colorScheme
  Surface(
    on, onChange, modifier.then(high), enabled, MaterialTheme.shapes.medium,
    if (on) colors.primary else colors.secondaryContainer, if (on) colors.onPrimary else colors.onSecondaryContainer,
  ) {
    Row(Modifier.padding(inside), Arrangement.spacedBy(Space.s), Alignment.CenterVertically) {
      if (on) Icon(Icons.Check, null, Modifier.size(20.dp))
      Text(text, style = MaterialTheme.typography.labelLarge)
    }
  }
}

/** One of a row to look at, with a [sign] of how it is. */
@Composable
fun Choice(text: String, chosen: Boolean, sign: (@Composable () -> Unit)? = null, onClick: () -> Unit) = FilterChip(
  chosen, onClick, { Text(text) }, leadingIcon = sign, shape = CircleShape,
  colors = FilterChipDefaults.filterChipColors(selectedContainerColor = MaterialTheme.colorScheme.primary, selectedLabelColor = MaterialTheme.colorScheme.onPrimary),
)

/** Only an icon, so its words are for a screen reader. */
@Composable
fun IconAction(icon: ImageVector, text: String, onClick: () -> Unit, modifier: Modifier = Modifier, enabled: Boolean = true) =
  IconButton(onClick, modifier, enabled) { Icon(icon, text) }

/** The same as a button that one sees. */
@Composable
fun SoftIcon(icon: ImageVector, text: String, onClick: () -> Unit, modifier: Modifier = Modifier, enabled: Boolean = true) =
  FilledTonalIconButton(onClick, modifier.size(48.dp), enabled, MaterialTheme.shapes.medium) { Icon(icon, text) }

/** The buttons under a form. */
@Composable
fun Buttons(modifier: Modifier = Modifier, content: @Composable RowScope.() -> Unit) = FlowRow(
  modifier.fillMaxWidth(),
  Arrangement.spacedBy(10.dp),
  Arrangement.spacedBy(10.dp),
  itemVerticalAlignment = Alignment.CenterVertically,
) { content() }
