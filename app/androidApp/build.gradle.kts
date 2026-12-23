// The app for Android: one activity around the app of :composeApp.
plugins {
  id("com.android.application")
  id("org.jetbrains.kotlin.plugin.compose")
}

android {
  namespace = "com.eschouten.aidetector.app"
  compileSdk = libs.versions.android.compile.sdk.get().toInt()
  defaultConfig {
    applicationId = "io.github.eschouten.aidetector"
    minSdk = libs.versions.android.min.sdk.get().toInt()
    targetSdk = libs.versions.android.target.sdk.get().toInt()
    versionCode = (rootProject.extra["buildVersion"] as String).substringBefore('.').toInt()
    versionName = rootProject.extra["appVersion"] as String
  }
  compileOptions {
    sourceCompatibility = JavaVersion.VERSION_21
    targetCompatibility = JavaVersion.VERSION_21
  }
  // Android only puts a version over another with the same signature. Without the key, a build for
  // release is not signed.
  val keystore = System.getenv("AIDETECTOR_KEYSTORE")?.let(::file)
  if (keystore != null) signingConfigs.create("release") {
    storeFile = keystore
    storePassword = System.getenv("AIDETECTOR_KEYSTORE_PASSWORD")
    keyAlias = "ai-detector"
    keyPassword = System.getenv("AIDETECTOR_KEYSTORE_PASSWORD")
  }
  buildTypes.named("release") { signingConfig = signingConfigs.findByName("release") }
}

dependencies {
  implementation(project(":composeApp"))
  implementation(libs.android.activity)
}
