rootProject.name = "ai-detector"

// The Android app is part of the build where there is an Android SDK, so that the rest builds without one.
val hasAndroid = listOf("ANDROID_HOME", "ANDROID_SDK_ROOT").any { name ->
  System.getenv(name)?.let { File(it).isDirectory } == true
}
gradle.extra["hasAndroid"] = hasAndroid

dependencyResolutionManagement {
  repositories {
    google { content { includeGroupByRegex("androidx\\..*|com\\.android.*|com\\.google\\.(android|firebase|mlkit|testing).*") } }
    // Google's copy of Maven Central, which refuses GitHub's computers less often.
    maven("https://maven-central.storage-download.googleapis.com/maven2/")
    mavenCentral()
  }
}

include(":composeApp")
if (hasAndroid) include(":androidApp")
