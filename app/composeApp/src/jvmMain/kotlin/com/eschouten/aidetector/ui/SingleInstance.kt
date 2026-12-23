package com.eschouten.aidetector.ui

import java.io.File
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import kotlin.concurrent.thread

/** One app per computer: starting it again shows the one that runs, `--quit` stops it. */
object SingleInstance {
  const val SHOW = 1
  const val QUIT = 2

  private var show: () -> Unit = {}
  private var quit: () -> Unit = {}

  /** Tells the one that runs [what]; false when none runs. */
  fun tell(data: File, what: Int): Boolean {
    val port = File(data, "desktop.port").takeIf { it.exists() }?.readText()?.trim()?.toIntOrNull() ?: return false
    return runCatching { Socket(InetAddress.getLoopbackAddress(), port).use { it.getOutputStream().write(what) } }.isSuccess
  }

  /** False when another one runs, which was told to show itself. */
  fun claim(data: File): Boolean {
    if (tell(data, SHOW)) return false
    val server = ServerSocket(0, 4, InetAddress.getLoopbackAddress())
    File(data, "desktop.port").writeText(server.localPort.toString())
    thread(isDaemon = true, name = "single instance") {
      while (!server.isClosed) runCatching {
        server.accept().use { if (it.getInputStream().read() == QUIT) quit() else show() }
      }
    }
    return true
  }

  fun onShow(action: () -> Unit) { show = action }
  fun onQuit(action: () -> Unit) { quit = action }
}
