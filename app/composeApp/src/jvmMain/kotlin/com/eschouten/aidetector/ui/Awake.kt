package com.eschouten.aidetector.ui

import com.eschouten.aidetector.ui.Installation.Os
import com.sun.jna.platform.win32.Kernel32

/**
 * Keeps the computer from going to sleep by itself while the detector watches; the screen may
 * still go dark. Told every half minute or so whether it watches ([watching]).
 */
object Awake {
  private var held: Process? = null

  fun watching(on: Boolean) {
    when (Installation.os) {
      // Each call counts as a moment of use, so the idle timer starts again.
      Os.Windows -> if (on) Kernel32.INSTANCE.SetThreadExecutionState(ES_SYSTEM_REQUIRED)
      // A helper of the system that holds it for as long as it runs, and stops when this app does.
      Os.Mac -> hold(on) { listOf("caffeinate", "-i", "-w", "$it") }
      Os.Linux -> hold(on) {
        listOf("systemd-inhibit", "--what=idle:sleep", "--who=AI Detector", "--why=Watching cameras",
          "tail", "--pid=$it", "-f", "/dev/null")
      }
    }
  }

  private fun hold(on: Boolean, command: (Long) -> List<String>) {
    val running = held?.isAlive == true
    if (on && !running) held = runCatching { ProcessBuilder(command(ProcessHandle.current().pid())).start() }.getOrNull()
    if (!on && running) held?.destroy().also { held = null }
  }

  private const val ES_SYSTEM_REQUIRED = 0x00000001
}
