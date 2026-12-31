package com.eschouten.aidetector.desktop

import java.io.File

/** Opens the app when a person signs in to the computer, without its window. */
object SignIn {
  /** What it is started with then. */
  const val BACKGROUND = "--background"

  private const val NAME = "AI Detector"

  /** Where versions 1.0 and 2.0 were, so that this one takes their place. */
  private const val WINDOWS = """HKCU\Software\Microsoft\Windows\CurrentVersion\Run"""
  private const val MAC = "io.github.eschouten.ai-detector"
  private val agent = File(Installation.home, "Library/LaunchAgents/$MAC.plist")
  private val entry = File(System.getenv("XDG_CONFIG_HOME") ?: "${Installation.home}/.config", "autostart/ai-detector.desktop")

  /** What an entry says that is turned off, here or in Ubuntu's own list of them. */
  private val OFF = setOf("Hidden=true", "X-GNOME-Autostart-enabled=false")

  /** Of the Ubuntu package, for everybody who has no entry of their own. */
  private val everybody = File("/etc/xdg/autostart/ai-detector.desktop")

  val isOn: Boolean
    get() = when (Installation.os) {
      Os.Windows -> run("reg", "query", WINDOWS, "/v", NAME)
      Os.Mac -> agent.isFile
      Os.Linux -> if (entry.isFile) entry.readLines().none(OFF::contains) else everybody.isFile
    }

  /** Only for a copy that was installed. */
  fun set(on: Boolean) {
    val program = Installation.program ?: return
    when (Installation.os) {
      Os.Windows ->
        if (on) run("reg", "add", WINDOWS, "/v", NAME, "/d", "\"$program\" $BACKGROUND", "/f")
        else run("reg", "delete", WINDOWS, "/v", NAME, "/f")
      Os.Mac -> if (on) agent.write(launchAgent()) else agent.delete()
      Os.Linux -> if (on && everybody.isFile) entry.delete() else entry.write(autostart(program, on))
    }
  }

  private fun File.write(text: String) {
    parentFile.mkdirs()
    writeText(text + "\n")
  }

  private fun launchAgent(): String {
    val app = Installation.app.toString().replace("&", "&amp;").replace("<", "&lt;")
    return """
      <?xml version="1.0" encoding="UTF-8"?>
      <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
      <plist version="1.0">
      <dict>
        <key>Label</key><string>$MAC</string>
        <key>ProgramArguments</key>
        <array><string>/usr/bin/open</string><string>-g</string><string>$app</string><string>--args</string><string>$BACKGROUND</string></array>
        <key>RunAtLoad</key><true/>
      </dict>
      </plist>
    """.trimIndent()
  }

  private fun autostart(program: File, on: Boolean) = """
    [Desktop Entry]
    Type=Application
    Name=$NAME
    Exec="$program" $BACKGROUND
    Hidden=${!on}
  """.trimIndent()

  private fun run(vararg command: String): Boolean =
    ProcessBuilder(*command).redirectErrorStream(true).redirectOutput(ProcessBuilder.Redirect.DISCARD).start().waitFor() == 0
}
