// How much room there is, and how a page fills it.
package com.eschouten.aidetector.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.compositionLocalOf
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.layout.Layout
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import com.eschouten.aidetector.texts.t

/** What fits in the window. */
@Immutable
data class Room(private val width: Dp) {
  /** One page at a time, and the way to the others below it for a thumb. */
  val phone get() = width < 720.dp

  /** Three pages beside each other instead of two. */
  val wide get() = width >= 1320.dp
}

val LocalRoom = compositionLocalOf { Room(0.dp) }

/** Goes back from a page; none where nothing lies under it. */
val LocalBack = compositionLocalOf<(() -> Unit)?> { null }

object PageWidth {
  /** To read or fill in. */
  val form = 640.dp

  /** To look at. */
  val media = 1080.dp

  /** All cameras together. */
  val wall = 1600.dp
}

/** The space beside what is on a page. */
val margin: Dp @Composable get() = if (LocalRoom.current.phone) 20.dp else 28.dp

/** From one side of a phone to the other, and a picture among the others elsewhere. */
@Composable
fun large(): Modifier = if (LocalRoom.current.phone) Modifier.fillMaxWidth() else Modifier.fillMaxWidth().clip(MaterialTheme.shapes.large)

/** What one looks at, and what there is to say of that. What can be done stands beside it, or under it
 *  where a long word needs the room. */
@Composable
fun Head(title: String, about: String?, actions: @Composable RowScope.() -> Unit = {}) = Row(
  Modifier.fillMaxWidth().padding(horizontal = margin), Arrangement.spacedBy(Space.m), Alignment.CenterVertically,
) {
  LocalBack.current?.let { SoftIcon(Icons.Back, t("Back"), it) }
  Layout(
    listOf({
      Column(verticalArrangement = Arrangement.spacedBy(Space.xs)) {
        Text(title, Modifier.semantics { heading() }, maxLines = 2, overflow = TextOverflow.Ellipsis, style = MaterialTheme.typography.headlineMedium)
        if (!about.isNullOrEmpty()) Quiet(about)
      }
    }, { Row { actions() } }),
    Modifier.weight(1f),
  ) { (words, buttons), constraints ->
    val loose = constraints.copy(minWidth = 0)
    val button = buttons.single().measure(loose)
    val room = constraints.maxWidth - button.width - Space.m.roundToPx()
    val beside = button.width == 0 || words.single().minIntrinsicWidth(constraints.maxHeight) <= room
    val word = words.single().measure(if (beside) loose.copy(maxWidth = maxOf(0, room)) else loose)
    val below = word.height + Space.m.roundToPx()
    val height = if (beside) maxOf(word.height, button.height) else below + button.height
    layout(constraints.maxWidth, height) {
      word.placeRelative(0, if (beside) (height - word.height) / 2 else 0)
      if (beside) button.placeRelative(constraints.maxWidth - button.width, (height - button.height) / 2) else button.placeRelative(0, below)
    }
  }
}

/** The top of a page, above what it scrolls itself. */
@Composable
fun PageFrame(
  title: String,
  modifier: Modifier = Modifier,
  width: Dp = Dp.Infinity,
  detail: String? = null,
  actions: @Composable RowScope.() -> Unit = {},
  content: @Composable BoxScope.() -> Unit,
) = Column(modifier.fillMaxSize(), horizontalAlignment = Alignment.CenterHorizontally) {
  Box(Modifier.widthIn(max = width).padding(top = Space.l, bottom = Space.m)) { Head(title, detail, actions) }
  Box(Modifier.weight(1f).fillMaxWidth(), Alignment.TopCenter, content = content)
}

/** What a list on a page keeps free around it. */
@Composable
fun pagePadding() = PaddingValues(start = margin, end = margin, top = Space.s, bottom = Space.xxl)

/** A page that scrolls as a whole. */
@Composable
fun Page(
  title: String,
  width: Dp = PageWidth.form,
  detail: String? = null,
  actions: @Composable RowScope.() -> Unit = {},
  content: @Composable ColumnScope.() -> Unit,
) = PageFrame(title, width = width + margin * 2, detail = detail, actions = actions) {
  Box(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).imePadding(), Alignment.TopCenter) {
    Column(Modifier.widthIn(max = width + margin * 2).fillMaxWidth().padding(pagePadding()), Arrangement.spacedBy(Space.xl), content = content)
  }
}

/** Something over the page: from below on a phone, and in the middle elsewhere. */
@Composable
fun Over(title: String, onClose: () -> Unit, width: Dp = 520.dp, detail: String? = null, content: @Composable ColumnScope.() -> Unit) {
  val phone = LocalRoom.current.phone
  // The title and the way out stay where they are while the rest scrolls.
  val inside: @Composable () -> Unit = {
    Column(Modifier.imePadding()) {
      Row(Modifier.fillMaxWidth().padding(start = Space.xl, end = if (phone) Space.xl else Space.m)) {
        Column(Modifier.weight(1f).padding(top = if (phone) 0.dp else Space.m), Arrangement.spacedBy(Space.xs)) {
          Text(title, Modifier.semantics { heading() }, style = MaterialTheme.typography.titleLarge)
          if (detail != null) Quiet(detail)
        }
        if (!phone) IconAction(Icons.Close, t("Close"), onClose)
      }
      Column(
        Modifier.weight(1f, fill = false).verticalScroll(rememberScrollState()).padding(horizontal = Space.xl).padding(top = Space.l, bottom = Space.xl),
        Arrangement.spacedBy(Space.l),
        content = content,
      )
    }
  }
  if (phone) {
    ModalBottomSheet(onClose, sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)) { inside() }
  } else {
    Dialog(onClose, DialogProperties(usePlatformDefaultWidth = false)) {
      Surface(
        Modifier.padding(Space.l).widthIn(max = width).fillMaxWidth(),
        MaterialTheme.shapes.extraLarge,
        MaterialTheme.colorScheme.surface,
      ) { Box(Modifier.padding(top = Space.m)) { inside() } }
    }
  }
}

/** Asks before something that cannot be undone. */
@Composable
fun Ask(title: String, text: String, yes: String, onYes: () -> Unit, onNo: () -> Unit, busy: Boolean = false) = AlertDialog(
  onDismissRequest = onNo,
  title = { Text(title, style = MaterialTheme.typography.titleLarge) },
  text = { Text(text, style = MaterialTheme.typography.bodyMedium) },
  confirmButton = { SideButton(yes, onYes, busy = busy, tone = Tone.Bad) },
  dismissButton = { QuietButton(t("Cancel"), onNo) },
)
