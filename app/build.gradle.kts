// The Kotlin, Compose and Android plugins come from one place, so they share a class loader.
buildscript {
  val hasAndroid = gradle.extra["hasAndroid"] as Boolean
  repositories {
    google { content { includeGroupByRegex("androidx\\..*|com\\.android.*|com\\.google\\.android.*|com\\.google\\.testing.*") } }
    maven("https://maven-central.storage-download.googleapis.com/maven2/")
    mavenCentral()
    gradlePluginPortal()
  }
  dependencies {
    val kotlin = "2.4.21"
    classpath("org.jetbrains.kotlin:kotlin-gradle-plugin:$kotlin")
    classpath("org.jetbrains.kotlin:kotlin-serialization:$kotlin")
    classpath("org.jetbrains.kotlin:compose-compiler-gradle-plugin:$kotlin")
    classpath("org.jetbrains.compose:compose-gradle-plugin:1.12.2")
    if (hasAndroid) classpath("com.android.tools.build:gradle:9.1.0")
  }
}

// The version of the release it is built for (AIDETECTOR_VERSION, as the detector's), else a development build.
extra["appVersion"] = providers.environmentVariable("AIDETECTOR_VERSION").orElse("0.0.0").get().removePrefix("v")
// One numbering across releases and previews (AIDETECTOR_BUILD_VERSION, <run>.0.0), as the desktop's.
extra["appBuild"] = providers.environmentVariable("AIDETECTOR_BUILD_VERSION").orElse("1.0.0").get().substringBefore(".").toInt()
extra["androidCompileSdk"] = 37
extra["androidMinSdk"] = 26
