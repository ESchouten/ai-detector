// The alerts that a phone got, which it shows wherever it is.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.navigationevent.NavigationEventInfo
import androidx.navigationevent.compose.NavigationBackHandler
import androidx.navigationevent.compose.rememberNavigationEventState
import com.eschouten.aidetector.LocalPages
import com.eschouten.aidetector.Route
import com.eschouten.aidetector.View
import com.eschouten.aidetector.app.Push
import com.eschouten.aidetector.app.Received
import com.eschouten.aidetector.app.Session
import com.eschouten.aidetector.texts.capital
import com.eschouten.aidetector.texts.moment
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.Clip
import com.eschouten.aidetector.ui.Head
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.LocalBack
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.Picture
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.QuietButton
import com.eschouten.aidetector.ui.Space
import com.eschouten.aidetector.ui.large
import com.eschouten.aidetector.ui.rememberWork

/** All of them, for where the server does not answer. */
@Composable
fun ReceivedList(push: Push) = Column(verticalArrangement = Arrangement.spacedBy(Space.xs)) {
  push.inbox.all.forEach { received ->
    Row(
      Modifier.fillMaxWidth().clip(MaterialTheme.shapes.small).clickable { push.opened = received.alert.event }.padding(vertical = Space.xs),
      Arrangement.spacedBy(Space.m), Alignment.CenterVertically,
    ) {
      Picture(received.picture, null, Modifier.size(96.dp, 60.dp).clip(MaterialTheme.shapes.small))
      Column(Modifier.weight(1f), Arrangement.spacedBy(2.dp)) {
        Text(received.alert.title, maxLines = 2, overflow = TextOverflow.Ellipsis, style = MaterialTheme.typography.labelLarge)
        Text(whenAndWhere(received), color = MaterialTheme.colorScheme.onSurfaceVariant, maxLines = 1, overflow = TextOverflow.Ellipsis, style = MaterialTheme.typography.bodySmall)
      }
    }
  }
}

private fun whenAndWhere(received: Received) = listOf(capital(moment(received.alert.at)), received.alert.text).filter(String::isNotEmpty).joinToString(" · ")

/** One of them, with what a person makes of it. The server hears that as soon as it answers. */
@Composable
fun ReceivedPage(push: Push, received: Received) {
  val session = LocalSession.current
  val pages = LocalPages.current
  val telling = rememberWork()
  val opening = rememberWork()
  val close = { push.opened = null }
  NavigationBackHandler(rememberNavigationEventState(NavigationEventInfo.None), onBackCompleted = close)
  CompositionLocalProvider(LocalBack provides close) {
    Column(Modifier.fillMaxSize().safeDrawingPadding().verticalScroll(rememberScrollState()).padding(top = Space.l, bottom = Space.xxl), Arrangement.spacedBy(18.dp)) {
      Head(received.alert.title, whenAndWhere(received))
      Viewer({
        val (picture, clip) = received.picture to received.clip
        if (clip == null) Picture(picture, null, large(), ContentScale.FillWidth)
        else Clip(clip, picture, Modifier.fillMaxWidth()) { "file://$clip" }
      }, {
        Text(t("Is this right?"), Modifier.padding(top = Space.xs).semantics { heading() }, style = MaterialTheme.typography.titleMedium)
        Verdict(received.right, telling.busy) { right ->
          push.inbox.judge(received.alert, right)
          telling.start { push.inbox.tell(session.api) }
        }
        if (received.right != null && !received.told && !telling.busy) Quiet(t("AI Detector hears this as soon as this phone is on its network."))
        if (session.state == Session.State.Open && session.reachable) {
          QuietButton(t("Show the recording"), {
            opening.start {
              val recording = session.api.recordingOf(received.alert.event)
              close()
              pages.go(Route.Site(View.Moment(recording.id)))
            }
          }, icon = Icons.Recordings, busy = opening.busy)
          ProblemNote(opening.problem)
        }
      }, {})
    }
  }
}
