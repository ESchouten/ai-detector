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
import androidx.compose.foundation.layout.heightIn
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
  /** One hand, so what one goes to most is at the bottom. */
  val phone get() = width < 640.dp

  /** A list, and beside it what is chosen in it. */
  val both get() = width >= 960.dp

  /** Words beside the icons of the pages, and beside the cameras what they recorded. */
  val wide get() = width >= 1180.dp
}

val LocalRoom = compositionLocalOf { Room(0.dp) }

/** Goes back from a page; none where nothing lies under it. */
val LocalBack = compositionLocalOf<(() -> Unit)?> { null }

object PageWidth {
  /** To read or fill in. */
  val form = 720.dp

  /** To look at one thing. */
  val media = 1080.dp
}

/** The space beside what is on a page. */
val margin: Dp @Composable get() = if (LocalRoom.current.phone) Space.l else Space.xl

/** The top of a page, above what it scrolls itself. */
@Composable
fun PageFrame(
  title: String,
  modifier: Modifier = Modifier,
  detail: String? = null,
  actions: @Composable RowScope.() -> Unit = {},
  content: @Composable BoxScope.() -> Unit,
) = Column(modifier.fillMaxSize()) {
  val back = LocalBack.current
  val phone = LocalRoom.current.phone
  Row(
    Modifier.fillMaxWidth().heightIn(min = if (phone) 60.dp else 76.dp)
      .padding(start = if (back != null) Space.xs else margin, end = Space.s),
    verticalAlignment = Alignment.CenterVertically,
  ) {
    if (back != null) IconAction(Icons.Back, t("Back"), back, Modifier.padding(end = Space.xs))
    Column(Modifier.weight(1f)) {
      Text(
        title,
        Modifier.semantics { heading() },
        maxLines = 1,
        overflow = TextOverflow.Ellipsis,
        style = if (phone) MaterialTheme.typography.titleLarge else MaterialTheme.typography.headlineSmall,
      )
      if (detail != null) Text(detail, maxLines = 1, overflow = TextOverflow.Ellipsis, color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall)
    }
    actions()
  }
  Box(Modifier.weight(1f).fillMaxWidth(), content = content)
}

/** What a list on a page keeps free around it. */
@Composable
fun pagePadding() = PaddingValues(start = margin, end = margin, top = Space.xs, bottom = Space.xxl)

/** A page that scrolls as a whole. */
@Composable
fun Page(
  title: String,
  width: Dp = PageWidth.form,
  detail: String? = null,
  actions: @Composable RowScope.() -> Unit = {},
  content: @Composable ColumnScope.() -> Unit,
) = PageFrame(title, detail = detail, actions = actions) {
  Box(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).imePadding()) {
    Column(Modifier.widthIn(max = width).fillMaxWidth().padding(pagePadding()), Arrangement.spacedBy(Space.xl), content = content)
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
