// The AI Detector app: one Compose UI for the desktop, the browser, Android and iPhone.
// Android is only configured with an Android SDK (ANDROID_HOME), so the rest builds without one.
rootProject.name = "ai-detector"

val hasAndroid = listOf("ANDROID_HOME", "ANDROID_SDK_ROOT").any { variable ->
  System.getenv(variable)?.let { File(it).isDirectory } == true
}
gradle.extra["hasAndroid"] = hasAndroid

dependencyResolutionManagement {
  repositories {
    google { content { includeGroupByRegex("androidx\\..*|com\\.android.*|com\\.google\\.android.*|com\\.google\\.testing.*") } }
    // Google's copy of Maven Central, which GitHub's computers are refused by less often (429).
    maven("https://maven-central.storage-download.googleapis.com/maven2/")
    mavenCentral()
  }
}

include(":shared", ":composeApp")
if (hasAndroid) include(":androidApp")
