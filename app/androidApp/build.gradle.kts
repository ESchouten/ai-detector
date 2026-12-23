// The Android app: an Activity around the Compose UI (:composeApp), paired with a detector elsewhere.
plugins {
  id("com.android.application")
  id("org.jetbrains.kotlin.plugin.compose")
}

android {
  namespace = "com.eschouten.aidetector.android"
  compileSdk { version = release(rootProject.extra["androidCompileSdk"] as Int) { minorApiLevel = 0 } }
  defaultConfig {
    applicationId = "io.github.eschouten.aidetector"
    minSdk = rootProject.extra["androidMinSdk"] as Int
    targetSdk = 36
    versionCode = rootProject.extra["appBuild"] as Int
    versionName = rootProject.extra["appVersion"] as String
  }
  compileOptions {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
  }
  buildFeatures { compose = true }
  // Release builds are signed with the project's own key when AIDETECTOR_KEYSTORE (a path) and
  // AIDETECTOR_KEYSTORE_PASSWORD (the store's and the key's) are set, so each version installs over
  // the one before; without them a release build is unsigned.
  val keystore = System.getenv("AIDETECTOR_KEYSTORE")?.let { file(it) }?.takeIf { it.isFile }
  if (keystore != null) {
    signingConfigs {
      create("release") {
        storeFile = keystore
        storePassword = System.getenv("AIDETECTOR_KEYSTORE_PASSWORD")
        keyAlias = "ai-detector"
        keyPassword = System.getenv("AIDETECTOR_KEYSTORE_PASSWORD")
      }
    }
  }
  buildTypes {
    release {
      isMinifyEnabled = false
      if (keystore != null) signingConfig = signingConfigs.getByName("release")
    }
  }
}

dependencies {
  implementation(project(":composeApp"))
  implementation("androidx.activity:activity-compose:1.12.2")
  implementation("org.jetbrains.compose.foundation:foundation:1.12.2")
  implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.11.0")
}
