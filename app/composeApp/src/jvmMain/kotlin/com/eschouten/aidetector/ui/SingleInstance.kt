package com.eschouten.aidetector.ui

import java.io.File
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import kotlin.concurrent.thread

/** One window of the app per computer: a second start asks the first to show itself. */
object SingleInstance {
  private var socket: ServerSocket? = null
  private var show: () -> Unit = {}

  /** False when another one runs, which was told to show itself. */
  fun claim(data: File): Boolean {
    val file = File(data, "desktop.port")
    file.takeIf { it.exists() }?.readText()?.trim()?.toIntOrNull()?.let { port ->
      val told = runCatching { Socket(InetAddress.getLoopbackAddress(), port).use { it.getOutputStream().write(1) } }.isSuccess
      if (told) return false
    }
    val server = ServerSocket(0, 4, InetAddress.getLoopbackAddress())
    socket = server
    file.writeText(server.localPort.toString())
    thread(isDaemon = true, name = "single instance") {
      while (!server.isClosed) runCatching { server.accept().use { show() } }
    }
    return true
  }

  fun onShow(action: () -> Unit) { show = action }
}
