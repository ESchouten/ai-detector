package com.eschouten.aidetector.desktop

import com.eschouten.aidetector.desktop.LocalServer.State
import com.eschouten.aidetector.desktop.LocalServer.Why
import com.sun.net.httpserver.HttpServer
import java.io.File
import java.net.InetSocketAddress
import java.nio.file.Files
import java.util.concurrent.TimeUnit
import kotlin.system.exitProcess
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.seconds
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout

/** A program that does as the server does: it notes where it listens, and stops when it is told to. */
object MadeUpServer {
  @JvmStatic
  fun main(args: Array<String>) {
    val data = File(System.getenv("AIDETECTOR_DATA_DIR"))
    if ("--no-port" in args) exitProcess(3)
    if ("--fails-once" in args && data.resolve("failed").createNewFile()) exitProcess(1)
    val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
    server.createContext("/api/v1/access") { it.use { asked -> asked.sendResponseHeaders(200, -1) } }
    server.start()
    data.resolve("server.json").writeText("""{"port":${server.address.port},"pid":${ProcessHandle.current().pid()}}""")
    val told = readlnOrNull()
    data.resolve("told").writeText("$told")
    exitProcess(0)
  }
}

class LocalServerTest {
  private val data: File = Files.createTempDirectory("app").toFile()

  @AfterTest
  fun clean() {
    data.deleteRecursively()
  }

  private fun command(vararg args: String) =
    listOf(ProcessHandle.current().info().command().get(), "-cp", System.getProperty("java.class.path"), MadeUpServer::class.java.name, *args)

  private suspend inline fun <reified T : State> LocalServer.becomes(): T = withTimeout(60.seconds) {
    while (state !is T) delay(20)
    state as T
  }

  private fun keeping(vararg args: String, look: suspend CoroutineScope.(LocalServer) -> Unit) = keeping(command(*args), look)

  private fun keeping(command: List<String>, look: suspend CoroutineScope.(LocalServer) -> Unit) = runBlocking {
    val server = LocalServer(data, command)
    val keeping = launch { server.keep() }
    try {
      look(server)
    } finally {
      server.stop()
      server.startNow()
      withTimeout(60.seconds) { keeping.join() }
    }
  }

  @Test
  fun aServerThatStoppedByItselfIsStartedAgainAndStopsWithTheApp() {
    keeping("--fails-once") { server ->
      assertEquals(Why.Other, server.becomes<State.Stopped>().why)
      server.startNow()
      val address = server.becomes<State.Running>().address
      assertTrue(address.startsWith("http://127.0.0.1:"))
    }
    assertEquals("quit", data.resolve("told").readText())
  }

  @Test
  fun itSaysWhyThereIsNoServer() {
    keeping("--no-port") { assertEquals(Why.NoPort, it.becomes<State.Stopped>().why) }
    keeping(listOf(data.resolve("nothing").path)) { assertEquals(Why.Unstartable, it.becomes<State.Stopped>().why) }
  }

  @Test
  fun aServerThatRunsAlreadyIsUsedAndLeftRunning() {
    val other = ProcessBuilder(command()).apply { environment()["AIDETECTOR_DATA_DIR"] = data.path }.start()
    try {
      runBlocking { withTimeout(60.seconds) { while (!data.resolve("server.json").exists()) delay(20) } }
      val port = data.resolve("server.json").readText().substringAfter("\"port\":").substringBefore(',')
      runBlocking {
        val server = LocalServer(data, command("--no-port"))
        val keeping = launch { server.keep() }
        assertEquals("http://127.0.0.1:$port", server.becomes<State.Running>().address)
        server.stop()
        keeping.cancel()
      }
      assertTrue(other.isAlive)
    } finally {
      other.destroy()
      other.waitFor(10, TimeUnit.SECONDS)
    }
  }
}
