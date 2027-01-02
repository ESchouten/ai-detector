// Has the server alert this phone, wherever that is.
package com.eschouten.aidetector.app

import com.eschouten.aidetector.api.Api
import com.eschouten.aidetector.api.Problem
import com.eschouten.aidetector.api.Server
import com.eschouten.aidetector.api.Subscription
import com.eschouten.aidetector.ui.Memory
import com.eschouten.aidetector.ui.Platform

/** How messages reach this phone, also while the app is closed. */
interface Push {
  val inbox: Inbox

  /** The event that a person wants to see, as they tapped its notification. */
  var opened: String?

  /** Whether this phone may show them, which it asks a person the first time. */
  suspend fun allowed(): Boolean

  /** Where the server with this [key] sends them. */
  suspend fun subscribe(key: String): Subscription
  fun unsubscribe()
}

/** Where the installation is that this phone shows. */
var Memory.server: Server?
  get() = kept("address")?.let { Server(it, kept("key")) }
  set(server) {
    keep("address", server?.address)
    keep("key", server?.key)
  }

/** The language that the installation spoke the last time. */
var Memory.language: String?
  get() = kept("language")
  set(language) = keep("language", language)

/** Under this name a phone keeps where its server was told to send alerts, or that a person wants none. */
private const val ALERTS = "alerts"
private const val NONE = "none"

/** Alerts this phone from now on. */
suspend fun Platform.beginAlerts(session: Session) {
  val push = push!!
  if (!push.allowed()) throw Problem(Problem.ALERTS_NOT_ALLOWED)
  subscribe(push, session)
}

suspend fun Platform.endAlerts(session: Session) {
  session.take(session.api.endAlerts())
  push!!.unsubscribe()
  keep(ALERTS, NONE)
}

private suspend fun Platform.subscribe(push: Push, session: Session) {
  val server = session.api.phoneAlerts()
  val here = push.subscribe(server.key)
  if (server.on && kept(ALERTS) == here.endpoint) return
  session.take(session.api.beginAlerts(here))
  keep(ALERTS, here.endpoint)
}

/** Brings the server up to date each time that this phone reaches it. Who puts the app on a phone wants
 *  its alerts, so it asks for them by itself the first time. */
suspend fun Platform.reached(session: Session) {
  val push = push ?: return
  try {
    push.inbox.tell(session.api)
    when (kept(ALERTS)) {
      null -> beginAlerts(session)
      NONE -> {}
      else -> subscribe(push, session)
    }
  } catch (problem: Problem) {
    if (problem.code == Problem.ALERTS_NOT_ALLOWED) keep(ALERTS, NONE)
  }
}

/** Messages to this phone go [here] from now on, which its server hears at once or when the app reaches it. */
suspend fun Memory.moved(here: Subscription) {
  if (kept(ALERTS) in listOf(null, NONE, here.endpoint)) return
  ask { it.beginAlerts(here) }?.let { keep(ALERTS, here.endpoint) }
}

/** Asks the server something while the app may be closed; none when it does not answer. */
suspend fun <T> Memory.ask(what: suspend (Api) -> T): T? = try {
  server?.let { Api(it, language).use { api -> what(api) } }
} catch (_: Problem) {
  null
}

/** Leaves the server that alerted this phone. */
fun Platform.forgetAlerts() {
  push?.unsubscribe()
  keep(ALERTS, null)
}
