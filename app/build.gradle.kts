// All plugins come from one class path, because the Kotlin plugin has to see the Android one.
buildscript {
  repositories {
    google { content { includeGroupByRegex("androidx\\..*|com\\.android.*|com\\.google\\.android.*|com\\.google\\.testing.*") } }
    maven("https://maven-central.storage-download.googleapis.com/maven2/")
    mavenCentral()
    gradlePluginPortal()
  }
  dependencies {
    classpath(libs.gradle.kotlin)
    classpath(libs.gradle.kotlin.serialization)
    classpath(libs.gradle.kotlin.compose)
    classpath(libs.gradle.compose)
    if (gradle.extra["hasAndroid"] as Boolean) classpath(libs.gradle.android)
  }
}

// The release it is built for, as the detector's version. Without one it is a development build.
extra["appVersion"] = providers.environmentVariable("AIDETECTOR_VERSION").orElse("0.0.0").get().removePrefix("v")
// <run>.0.0: one numbering of releases and previews together, which stores and updaters compare.
extra["buildVersion"] = providers.environmentVariable("AIDETECTOR_BUILD_VERSION").orElse("1.0.0").get()
