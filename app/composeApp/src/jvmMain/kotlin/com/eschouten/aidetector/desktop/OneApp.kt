package com.eschouten.aidetector.desktop

import java.io.File
import java.net.StandardProtocolFamily
import java.net.UnixDomainSocketAddress
import java.nio.ByteBuffer
import java.nio.channels.ServerSocketChannel
import java.nio.channels.SocketChannel
import kotlin.concurrent.thread

/** There is one app on a computer. Whoever starts another gets that one, by a socket in the [data]
 *  folder that only answers as long as it runs. */
class OneApp(data: File) {
  private val socket = File(data, "app.sock")
  private val address = UnixDomainSocketAddress.of(socket.path)

  enum class Ask { Nothing, Show, Quit }

  /** Asks the one that runs for something; false when none does. When it was to quit, it has quit
   *  as this returns. */
  fun ask(what: Ask): Boolean {
    val one = runCatching { SocketChannel.open(address) }.getOrNull() ?: return false
    one.use {
      it.write(ByteBuffer.wrap(byteArrayOf(what.ordinal.toByte())))
      if (what == Ask.Quit) runCatching { it.read(ByteBuffer.allocate(1)) }
    }
    return true
  }

  /** This is the one from now on. On a computer without such sockets, there can be more. */
  fun listen(asked: (Ask) -> Unit) {
    socket.delete()
    val server = runCatching { ServerSocketChannel.open(StandardProtocolFamily.UNIX).bind(address) }.getOrNull() ?: return
    thread(isDaemon = true, name = "one app") {
      while (true) {
        val other = server.accept()
        val byte = ByteBuffer.allocate(1)
        val what = if (runCatching { other.read(byte) }.getOrDefault(-1) == 1) Ask.entries.getOrNull(byte[0].toInt()) else null
        // Who asked to quit hears that it did when the system closes this.
        if (what != Ask.Quit) other.close()
        if (what != null) asked(what)
      }
    }
  }
}
