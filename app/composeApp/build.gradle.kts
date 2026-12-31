import org.jetbrains.kotlin.gradle.ExperimentalWasmDsl
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
  id("org.jetbrains.kotlin.multiplatform")
  id("org.jetbrains.kotlin.plugin.compose")
  id("org.jetbrains.kotlin.plugin.serialization")
  id("org.jetbrains.compose")
}

kotlin {
  jvm { compilerOptions { jvmTarget = JvmTarget.JVM_21 } }
  @OptIn(ExperimentalWasmDsl::class)
  wasmJs {
    browser { commonWebpackConfig { outputFileName = "app.js" } }
    binaries.executable()
  }
  listOf(iosArm64(), iosSimulatorArm64()).forEach { target ->
    target.binaries.framework {
      baseName = "AiDetector"
      isStatic = true
    }
  }

  // Skia draws the app everywhere but on Android.
  applyDefaultHierarchyTemplate {
    common {
      group("skiko") {
        withJvm()
        withIos()
        withWasmJs()
      }
    }
  }

  compilerOptions {
    optIn.addAll(
      "androidx.compose.foundation.layout.ExperimentalLayoutApi",
      "androidx.compose.material3.ExperimentalMaterial3Api",
      "kotlinx.coroutines.ExperimentalCoroutinesApi",
      "kotlinx.serialization.ExperimentalSerializationApi",
    )
  }

  sourceSets {
    commonMain.dependencies {
      implementation(libs.compose.runtime)
      implementation(libs.compose.foundation)
      implementation(libs.compose.material3)
      implementation(libs.compose.resources)
      implementation(libs.compose.ui)
      implementation(libs.compose.video)
      implementation(libs.navigation3)
      implementation(libs.lifecycle)
      implementation(libs.coil)
      implementation(libs.coil.ktor)
      implementation(libs.qrose)
      implementation(libs.coroutines)
      implementation(libs.kotlinx.datetime)
      implementation(libs.kotlinx.serialization)
      implementation(libs.ktor)
      implementation(libs.ktor.websockets)
    }
    jvmMain.dependencies {
      implementation(compose.desktop.currentOs)
      implementation(libs.coroutines.swing)
      implementation(libs.ktor.cio)
    }
    jvmTest.dependencies {
      implementation(kotlin("test"))
      implementation(libs.compose.ui.test)
      implementation(libs.json.schema)
      implementation(libs.ktor.server)
      implementation(libs.ktor.server.websockets)
    }
    wasmJsMain.dependencies {
      implementation(libs.kotlinx.browser)
      implementation(libs.ktor.js)
      implementation(libs.navigation3.browser)
    }
    iosMain.dependencies {
      implementation(libs.dns.sd)
      implementation(libs.ktor.darwin)
    }
  }
}

// The tests hold the app against what it shares with the detector and the installers.
tasks.withType<Test>().configureEach {
  val repository = rootDir.parentFile
  systemProperty("repository", repository)
  inputs.files(repository.resolve("config"), repository.resolve("distribution/fixtures"), "src").withPathSensitivity(PathSensitivity.RELATIVE)
}

compose.resources { packageOfResClass = "com.eschouten.aidetector.resources" }

// The app for computers. distribution/build.py puts the detector, which is also the server, beside
// what lies here, which is the app for browsers, and makes the installers.
val beside = layout.buildDirectory.dir("app-resources")
compose.desktop.application {
  mainClass = "com.eschouten.aidetector.desktop.MainKt"
  // It runs day and night beside the detector, mostly without its window. These take the least memory
  // for that, and its window is as quick with them.
  jvmArgs("-XX:+UseSerialGC", "-XX:TieredStopAtLevel=1", "-Xms16m")
  nativeDistributions {
    packageName = "AI Detector"
    // Windows and the Mac want a first number above 0, which a preview (0.0.<run>) has not.
    packageVersion = (rootProject.extra["appVersion"] as String).takeUnless { it.startsWith("0.") } ?: "1.0.0"
    modules("java.net.http", "jdk.crypto.ec", "jdk.unsupported")
    appResourcesRootDir = beside
    macOS {
      iconFile = file("icons/AI Detector.icns")
      // That of versions 1.0 and 2.0, so that it is the same app to the Mac.
      bundleID = "io.github.eschouten.ai-detector"
      minimumSystemVersion = "14.0"
      infoPlist {
        extraKeysRawXml = """
          <key>NSLocalNetworkUsageDescription</key>
          <string>AI Detector connects to cameras on your local network to watch them and record what happens.</string>
        """
      }
    }
    windows { iconFile = file("icons/app.ico") }
    linux { iconFile = file("icons/app.png") }
  }
}
val browserApp by tasks.registering(Sync::class) {
  from(tasks.named("wasmJsBrowserDistribution"))
  into(beside.map { it.dir("common/app-web") })
}
tasks.matching { it.name == "prepareAppResources" }.configureEach { dependsOn(browserApp) }
if (findProject(":androidApp") != null) apply(from = "android.gradle")
