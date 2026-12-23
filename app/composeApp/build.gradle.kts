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

  compilerOptions {
    optIn.addAll(
      "androidx.compose.foundation.layout.ExperimentalLayoutApi",
      "androidx.compose.material3.ExperimentalMaterial3Api",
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
      implementation(libs.navigation3.adaptive)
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
    iosMain.dependencies { implementation(libs.ktor.darwin) }
  }
}

// The tests hold the app against what it shares with the detector and the installers.
tasks.withType<Test>().configureEach {
  val repository = rootDir.parentFile
  systemProperty("repository", repository)
  inputs.files(repository.resolve("config"), repository.resolve("distribution/fixtures"), "src").withPathSensitivity(PathSensitivity.RELATIVE)
}

compose.resources { packageOfResClass = "com.eschouten.aidetector.resources" }

// The app for computers, which distribution/build.py makes into installers. Beside the program lie
// the detector, which is also the server, release.json, and the app for browsers.
val beside = layout.buildDirectory.dir("app-resources")
compose.desktop.application {
  mainClass = "com.eschouten.aidetector.desktop.MainKt"
  nativeDistributions {
    packageName = "AI Detector"
    // A preview is 0.0.<run>, but Windows and the Mac want a first number above 0.
    val version = (rootProject.extra["appVersion"] as String).takeUnless { it.startsWith("0.") } ?: "1.0.0"
    packageVersion = version
    modules("java.net.http", "jdk.crypto.ec", "jdk.unsupported")
    appResourcesRootDir = beside
    macOS {
      iconFile = file("icons/AI Detector.icns")
      // That of version 1.0, so that it is the same app to the Mac.
      bundleID = "io.github.eschouten.ai-detector"
      packageBuildVersion = rootProject.extra["buildVersion"] as String
      minimumSystemVersion = "14.0"
      infoPlist {
        // The updater of version 1.0 wants to see that an update carries the release key too.
        val key = System.getenv("AIDETECTOR_UPDATE_KEY")?.let { "<key>SUPublicEDKey</key><string>$it</string>" }.orEmpty()
        extraKeysRawXml = """
          <key>NSLocalNetworkUsageDescription</key>
          <string>AI Detector connects to cameras on your local network to watch them and record what happens.</string>
          $key
        """
      }
    }
    windows { iconFile = file("icons/app.ico") }
    linux {
      packageName = "ai-detector"
      iconFile = file("icons/app.png")
    }
  }
}
val browserApp by tasks.registering(Sync::class) {
  from(tasks.named("wasmJsBrowserDistribution"))
  into(beside.map { it.dir("common/app-web") })
}
tasks.matching { it.name == "prepareAppResources" }.configureEach { dependsOn(browserApp) }
if (findProject(":androidApp") != null) apply(from = "android.gradle")
