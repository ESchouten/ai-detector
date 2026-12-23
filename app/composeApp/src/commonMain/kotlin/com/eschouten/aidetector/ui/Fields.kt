// What a person fills in or chooses.
package com.eschouten.aidetector.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.Checkbox
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.RadioButton
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.input.VisualTransformation
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.texts.t

@Composable
fun Field(
  label: String,
  value: String,
  onChange: (String) -> Unit,
  modifier: Modifier = Modifier,
  help: String? = null,
  example: String? = null,
  secret: Boolean = false,
  keyboard: KeyboardType = KeyboardType.Text,
  onDone: (() -> Unit)? = null,
  style: TextStyle = MaterialTheme.typography.bodyLarge,
) {
  var shown by remember { mutableStateOf(!secret) }
  OutlinedTextField(
    value,
    onChange,
    modifier.fillMaxWidth(),
    label = { Text(label) },
    placeholder = example?.let { { Text(it, color = MaterialTheme.colorScheme.outline) } },
    supportingText = help?.let { { Text(it) } },
    singleLine = true,
    textStyle = style,
    shape = MaterialTheme.shapes.medium,
    visualTransformation = if (shown) VisualTransformation.None else PasswordVisualTransformation(),
    keyboardOptions = KeyboardOptions(
      autoCorrectEnabled = keyboard == KeyboardType.Text && !secret,
      keyboardType = if (secret) KeyboardType.Password else keyboard,
      imeAction = if (onDone == null) ImeAction.Next else ImeAction.Done,
    ),
    keyboardActions = KeyboardActions(onDone = { onDone?.invoke() }),
    trailingIcon = if (!secret) null else {
      {
        val text = if (shown) t("Hide") else t("Show")
        IconAction(if (shown) Icons.Hide else Icons.Show, text, { shown = !shown })
      }
    },
  )
}

/** A line that is on or off. */
@Composable
fun SwitchLine(
  title: String,
  on: Boolean,
  onChange: (Boolean) -> Unit,
  detail: String? = null,
  icon: ImageVector? = null,
  enabled: Boolean = true,
) = Row(
  Modifier.fillMaxWidth().background(MaterialTheme.colorScheme.surfaceContainerLow)
    .toggleable(on, enabled = enabled, role = Role.Switch, onValueChange = onChange),
) {
  Line(title, detail, icon) { Switch(on, onCheckedChange = null, enabled = enabled) }
}

/** A line that is chosen or not, beside others that can be chosen too. */
@Composable
fun CheckLine(
  title: String,
  on: Boolean,
  onChange: (Boolean) -> Unit,
  detail: String? = null,
  enabled: Boolean = true,
  more: @Composable RowScope.() -> Unit = {},
) = Row(
  Modifier.fillMaxWidth().background(MaterialTheme.colorScheme.surfaceContainerLow)
    .toggleable(on, enabled = enabled, role = Role.Checkbox, onValueChange = onChange),
) {
  Line(title, detail) {
    more()
    Checkbox(on, onCheckedChange = null, enabled = enabled)
  }
}

/** One line of a few, of which one is chosen. */
@Composable
fun ChoiceLine(title: String, chosen: Boolean, onChoose: () -> Unit, detail: String? = null, enabled: Boolean = true) = Row(
  Modifier.fillMaxWidth().background(MaterialTheme.colorScheme.surfaceContainerLow)
    .selectable(chosen, enabled = enabled, role = Role.RadioButton, onClick = onChoose),
) {
  Line(title, detail) { RadioButton(chosen, onClick = null, enabled = enabled) }
}

/** One of a few, which all fit beside each other. */
@Composable
fun <T> OneOf(options: List<Pair<T, String>>, chosen: T, onChoose: (T) -> Unit, modifier: Modifier = Modifier) =
  SingleChoiceSegmentedButtonRow(modifier) {
    options.forEachIndexed { index, (option, text) ->
      SegmentedButton(
        option == chosen,
        { onChoose(option) },
        SegmentedButtonDefaults.itemShape(index, options.size),
        icon = {},
        label = { Text(text, maxLines = 1, overflow = TextOverflow.Ellipsis) },
      )
    }
  }

/** One of many, in a menu that opens from what is chosen. */
@Composable
fun <T> Pick(
  label: String,
  options: List<Pair<T, String>>,
  chosen: T,
  onPick: (T) -> Unit,
  modifier: Modifier = Modifier,
  icon: ImageVector? = null,
) {
  var open by remember { mutableStateOf(false) }
  Box(modifier) {
    FilterChip(
      selected = chosen != null,
      onClick = { open = true },
      label = {
        val text = options.find { it.first == chosen }?.second
        Text(if (chosen == null || text == null) label else text, maxLines = 1, overflow = TextOverflow.Ellipsis)
      },
      leadingIcon = icon?.let { { Icon(it, null, Modifier.size(18.dp)) } },
      trailingIcon = { Icon(Icons.Expand, null, Modifier.size(18.dp)) },
    )
    DropdownMenu(open, { open = false }, Modifier.heightIn(max = 420.dp)) {
      options.forEach { (option, text) ->
        DropdownMenuItem(
          text = { Text(text) },
          onClick = {
            open = false
            onPick(option)
          },
          trailingIcon = { if (option == chosen) Icon(Icons.Check, null, Modifier.size(18.dp)) },
        )
      }
    }
  }
}

/** What else can be done, behind three dots. */
@Composable
fun MoreMenu(vararg actions: Pair<String, () -> Unit>) {
  var open by remember { mutableStateOf(false) }
  Box {
    IconAction(Icons.More, t("More"), { open = true })
    DropdownMenu(open, { open = false }) {
      actions.forEach { (text, act) ->
        DropdownMenuItem({ Text(text) }, {
          open = false
          act()
        })
      }
    }
  }
}
