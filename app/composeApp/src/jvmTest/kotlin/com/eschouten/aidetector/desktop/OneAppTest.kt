package com.eschouten.aidetector.desktop

import com.eschouten.aidetector.desktop.OneApp.Ask
import java.nio.file.Files
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class OneAppTest {
  @Test
  fun aSecondAppReachesTheOneThatRuns() {
    val data = Files.createTempDirectory("app").toFile()
    try {
      assertFalse(OneApp(data).ask(Ask.Show), "none runs yet")
      // What an app that was killed left behind is in nobody's way.
      data.resolve("app.sock").writeText("")
      assertFalse(OneApp(data).ask(Ask.Show))

      val asked = LinkedBlockingQueue<Ask>()
      OneApp(data).listen(asked::add)
      listOf(Ask.Show, Ask.Nothing, Ask.Show).forEach {
        assertTrue(OneApp(data).ask(it))
        assertEquals(it, asked.poll(5, TimeUnit.SECONDS))
      }
    } finally {
      data.deleteRecursively()
    }
  }
}
