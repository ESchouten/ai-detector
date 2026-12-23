package com.eschouten.aidetector.ui

import com.eschouten.aidetector.ui.Installation.Os
import java.io.File

/**
 * Opening the app when the person signs in, in the tray ([BACKGROUND]): the Run key on Windows
 * (where 1.0 wrote it too), a LaunchAgent on a Mac, an autostart entry on Ubuntu (where the
 * package puts one for everyone, which an entry of the person's own of the same name overrides).
 */
object SignIn {
  /** The argument the app is opened with at sign-in. */
  const val BACKGROUND = "--background"

  private val home = File(System.getProperty("user.home"))
  private const val RUN = """HKCU\Software\Microsoft\Windows\CurrentVersion\Run"""
  private const val NAME = "AI Detector"
  private val agent = File(home, "Library/LaunchAgents/io.github.eschouten.ai-detector.plist")
  private val autostart = File(System.getenv("XDG_CONFIG_HOME") ?: "$home/.config", "autostart/ai-detector.desktop")
  private val everyone = File("/etc/xdg/autostart/ai-detector.desktop")

  fun isSet(): Boolean = when (Installation.os) {
    Os.Windows -> run("reg", "query", RUN, "/v", NAME)
    Os.Mac -> agent.isFile
    Os.Linux -> if (autostart.isFile) !autostart.readText().lines().contains("Hidden=true") else everyone.isFile
  }

  /** Turns it on or off; on again also puts the path of this copy and [BACKGROUND] in, which
   *  an entry 1.0 wrote does not have. */
  fun set(on: Boolean) {
    val exe = Installation.executable ?: return
    when (Installation.os) {
      Os.Windows ->
        if (on) run("reg", "add", RUN, "/v", NAME, "/t", "REG_SZ", "/d", "\"${exe.path}\" $BACKGROUND", "/f")
        else run("reg", "delete", RUN, "/v", NAME, "/f")
      Os.Mac ->
        if (on) {
          agent.parentFile.mkdirs()
          agent.writeText(launchAgent(Installation.macApp ?: exe))
        } else agent.delete()
      Os.Linux -> {
        autostart.parentFile.mkdirs()
        if (on && everyone.isFile) autostart.delete()
        else autostart.writeText(desktopEntry(exe, on))
      }
    }
  }

  private fun launchAgent(app: File) = """
    <?xml version="1.0" encoding="UTF-8"?>
    <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
    <plist version="1.0">
    <dict>
      <key>Label</key><string>io.github.eschouten.ai-detector</string>
      <key>ProgramArguments</key>
      <array><string>/usr/bin/open</string><string>-g</string><string>${xml(app.path)}</string><string>--args</string><string>$BACKGROUND</string></array>
      <key>RunAtLoad</key><true/>
    </dict>
    </plist>
  """.trimIndent() + "\n"

  private fun desktopEntry(exe: File, on: Boolean) = buildString {
    appendLine("[Desktop Entry]")
    appendLine("Type=Application")
    appendLine("Name=AI Detector")
    appendLine("Exec=\"${exe.path}\" $BACKGROUND")
    if (!on) appendLine("Hidden=true")
  }

  private fun xml(text: String) = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

  private fun run(vararg command: String): Boolean = runCatching {
    ProcessBuilder(*command).redirectErrorStream(true).redirectOutput(ProcessBuilder.Redirect.DISCARD).start().waitFor() == 0
  }.getOrDefault(false)
}
