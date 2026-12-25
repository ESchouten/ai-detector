// Connecting a chat on Telegram: a person opens a link there, and says that it is the right one.
package com.eschouten.aidetector.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import com.eschouten.aidetector.api.ChatKind
import com.eschouten.aidetector.api.PairingLink
import com.eschouten.aidetector.api.PairingState
import com.eschouten.aidetector.api.Problem
import com.eschouten.aidetector.texts.t
import com.eschouten.aidetector.ui.Buttons
import com.eschouten.aidetector.ui.ChoiceLine
import com.eschouten.aidetector.ui.Field
import com.eschouten.aidetector.ui.Group
import com.eschouten.aidetector.ui.Icons
import com.eschouten.aidetector.ui.LocalPlatform
import com.eschouten.aidetector.ui.LocalScope
import com.eschouten.aidetector.ui.LocalSession
import com.eschouten.aidetector.ui.MainButton
import com.eschouten.aidetector.ui.OneOf
import com.eschouten.aidetector.ui.ProblemNote
import com.eschouten.aidetector.ui.Quiet
import com.eschouten.aidetector.ui.QuietButton
import com.eschouten.aidetector.ui.ScanCode
import com.eschouten.aidetector.ui.Section
import com.eschouten.aidetector.ui.SideButton
import com.eschouten.aidetector.ui.Space
import com.eschouten.aidetector.ui.Step
import com.eschouten.aidetector.ui.rememberWork
import kotlinx.coroutines.launch

/** A chat that somebody saw a message arrive in. */
data class PairedWith(val token: String, val id: String, val name: String)

@Composable
fun Pairing(onPaired: (PairedWith) -> Unit) {
  val session = LocalSession.current
  val bots = session.snapshot.recipients.distinctBy { it.token }
  var own by remember { mutableStateOf(bots.isEmpty()) }
  var token by remember { mutableStateOf(bots.firstOrNull()?.token.orEmpty()) }
  var kind by remember { mutableStateOf(ChatKind.Private) }
  var link by remember { mutableStateOf<PairingLink?>(null) }
  var byHand by remember { mutableStateOf(false) }
  val work = rememberWork()

  link?.let { opened ->
    Linked(
      opened,
      onPaired = { id, name -> onPaired(PairedWith(token.trim(), id, name)) },
      onStopped = {
        link = null
        work.problem = it
      },
    )
    return
  }
  if (bots.isNotEmpty()) Group(t("The bot that sends the alerts")) {
    fun use(new: Boolean) {
      own = new
      token = if (new) "" else bots.first().token
    }
    ChoiceLine(t("The bot that you made earlier"), !own, { use(false) })
    ChoiceLine(t("Another bot"), own, { use(true) })
  }
  var step = 0
  if (own) {
    Step(++step, t("Make a bot that sends the alerts")) {
      // The command does not break after its slash.
      Quiet(t("Open BotFather in Telegram and send it {command}. It asks for a name and a user name, and then gives you a token.", "command" to "/\u2060newbot"))
      val platform = LocalPlatform.current
      SideButton(t("Open BotFather"), { platform.open("https://t.me/BotFather?text=%2Fnewbot") }, icon = Icons.Telegram)
    }
    Step(++step, t("Fill in its token")) {
      Field(t("Token"), token, { token = it }, example = "123456789:AbC…", secret = true, help = t("Whoever has this token can send messages as the bot."))
    }
  }
  val ready = token.isNotBlank()
  if (byHand) ByHand(token.trim(), onPaired)
  else {
    val connect = { work.start { link = session.api.beginTelegram(token.trim(), kind) } }
    val where: @Composable () -> Unit = {
      OneOf(listOf(ChatKind.Private to t("My phone"), ChatKind.Group to t("A group"), ChatKind.Channel to t("A channel")), kind, { kind = it })
    }
    if (own) Step(++step, t("Choose where the alerts go")) { where() }
    else Section(t("Choose where the alerts go")) { where() }
    ProblemNote(work.problem)
    Buttons {
      MainButton(t("Connect"), connect, busy = work.busy, enabled = ready)
      QuietButton(t("I have a chat ID"), { byHand = true }, enabled = ready && !work.busy)
    }
  }
}

/** The link that a person opens in Telegram, and how far they are there. */
@Composable
private fun Linked(link: PairingLink, onPaired: (String, String) -> Unit, onStopped: (Problem?) -> Unit) {
  val api = LocalSession.current.api
  val platform = LocalPlatform.current
  val scope = LocalScope.current
  val paired by rememberUpdatedState(onPaired)
  val stopped by rememberUpdatedState(onStopped)
  var step by remember { mutableStateOf(PairingState.Step.Open) }
  LaunchedEffect(link) {
    try {
      while (true) {
        val state = api.pollTelegram(link.id)
        step = state.step
        state.chat?.takeIf { state.step == PairingState.Step.Connected }?.let { return@LaunchedEffect paired(it.id, it.name) }
      }
    } catch (problem: Problem) {
      stopped(problem)
    }
  }
  DisposableEffect(link) {
    onDispose { if (step != PairingState.Step.Connected) scope.launch { runCatching { api.cancelTelegram(link.id) } } }
  }
  FlowRow(horizontalArrangement = Arrangement.spacedBy(Space.xl), verticalArrangement = Arrangement.spacedBy(Space.l)) {
    ScanCode(link.url, t("Link to the bot in Telegram"))
    Column(Modifier.widthIn(max = 340.dp), Arrangement.spacedBy(Space.m)) {
      Text(t("Scan this with a phone, or open Telegram on this device."), style = MaterialTheme.typography.bodyMedium)
      SideButton(t("Open Telegram"), { platform.open(link.url) }, icon = Icons.Telegram)
      Row(horizontalArrangement = Arrangement.spacedBy(Space.m), verticalAlignment = Alignment.CenterVertically) {
        CircularProgressIndicator(Modifier.size(18.dp), strokeWidth = 2.dp)
        Quiet(
          when (step) {
            PairingState.Step.Open -> t("Then tap Start there.")
            PairingState.Step.Choose -> t("Choose the group or channel there.")
            else -> t("There is a message. Tap the button under it.")
          },
        )
      }
      QuietButton(t("Cancel"), { onStopped(null) })
    }
  }
}

/** For a chat whose ID somebody has, which has to show a test message first. */
@Composable
private fun ByHand(token: String, onPaired: (PairedWith) -> Unit) {
  val api = LocalSession.current.api
  var chat by remember { mutableStateOf("") }
  var sent by remember(chat, token) { mutableStateOf(false) }
  val work = rememberWork()
  val send = {
    work.start {
      api.testTelegram(token, chat.trim())
      sent = true
    }
  }
  Field(t("Chat ID"), chat, { chat = it }, example = "-1001234567890", keyboard = KeyboardType.Ascii, onDone = { if (chat.isNotBlank()) send() })
  ProblemNote(work.problem)
  if (sent) Quiet(t("A test message was sent. Did it arrive in the right chat?"))
  Buttons {
    if (sent) MainButton(t("Yes, it arrived"), { onPaired(PairedWith(token, chat.trim(), "")) })
    if (sent) QuietButton(t("Send it again"), send, busy = work.busy)
    else MainButton(t("Send a test message"), send, busy = work.busy, enabled = chat.isNotBlank() && token.isNotBlank())
  }
}
