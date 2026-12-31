package com.eschouten.aidetector.desktop

import java.io.File
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertFalse
import kotlin.test.assertTrue
import org.junit.Assume.assumeTrue

class SignInTest {
  @Test
  fun `Windows opens the app at sign-in without its window until it is turned off`() {
    assumeTrue(Installation.os == Os.Windows)
    val own = """HKCU\Software\AI Detector test"""
    val key = SignIn.RunKey(own)
    try {
      assertFalse(key.isOn)
      assertTrue(key.add(File("""C:\Users\Jan de Boer\AI Detector.exe""")))
      assertTrue(key.isOn)
      val entry = ProcessBuilder("reg", "query", own).start().inputReader().readText()
      assertContains(entry, """"C:\Users\Jan de Boer\AI Detector.exe" --background""")
      key.delete()
      assertFalse(key.isOn)
    } finally {
      ProcessBuilder("reg", "delete", own, "/f").start().waitFor()
    }
  }
}
