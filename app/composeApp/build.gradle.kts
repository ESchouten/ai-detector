// The UI, one code base for the desktop, the browser (wasm), Android and iPhone. The desktop app
// starts the server on its computer; the browser's page is served by that server.
plugins {
  id("org.jetbrains.kotlin.multiplatform")
  id("org.jetbrains.kotlin.plugin.compose")
  id("org.jetbrains.kotlin.plugin.serialization")
  id("org.jetbrains.compose")
}

kotlin {
  jvm { compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) } }
  @OptIn(org.jetbrains.kotlin.gradle.ExperimentalWasmDsl::class)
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

  sourceSets {
    commonMain.dependencies {
      api(project(":shared"))
      implementation("org.jetbrains.compose.runtime:runtime:1.12.2")
      implementation("org.jetbrains.compose.foundation:foundation:1.12.2")
      implementation("org.jetbrains.compose.ui:ui:1.12.2")
      implementation("org.jetbrains.compose.components:components-resources:1.12.2")
      implementation("org.jetbrains.compose.material3:material3:1.9.0")
      implementation("org.jetbrains.compose.material3:material3-adaptive-navigation-suite:1.9.0")
      implementation("org.jetbrains.compose.material:material-icons-extended:1.7.3")
      implementation("io.github.kdroidfilter:composemediaplayer:0.11.4")
    }
    jvmTest.dependencies {
      implementation(kotlin("test"))
      @OptIn(org.jetbrains.compose.ExperimentalComposeLibrary::class)
      implementation(compose.uiTest)
      implementation(compose.desktop.currentOs)
      implementation("io.ktor:ktor-client-mock:3.6.1")
    }
    jvmMain.dependencies {
      implementation(compose.desktop.currentOs)
      implementation("org.jetbrains.kotlinx:kotlinx-coroutines-swing:1.11.0")
      // Keeping Windows awake while the detector watches (Awake.kt).
      implementation("net.java.dev.jna:jna-platform:5.19.1")
    }
    wasmJsMain.dependencies {
      implementation("org.jetbrains.kotlinx:kotlinx-browser:0.5.0")
    }
  }
}

compose.resources {
  publicResClass = false
  packageOfResClass = "com.eschouten.aidetector.ui.resources"
}

// The desktop app, which installers put on Windows, macOS and Ubuntu (distribution/build.py):
// beside it among its resources (build/app-resources/common) the frozen detector, which is also
// the server, release.json, and the app for browsers, which the server serves to phones.
compose.desktop {
  application {
    mainClass = "com.eschouten.aidetector.ui.MainKt"
    nativeDistributions {
      packageName = "AI Detector"
      // A preview is 0.0.<run>; macOS and Windows want a first number above 0.
      val version = (rootProject.extra["appVersion"] as String).let { if (it.startsWith("0.")) "1.0.0" else it }
      packageVersion = version
      modules("java.net.http", "jdk.crypto.ec", "jdk.unsupported")
      appResourcesRootDir.set(layout.buildDirectory.dir("app-resources"))
      macOS {
        iconFile.set(project.file("icons/AI Detector.icns"))
        // As 1.0's, so that macOS knows it as the same app.
        bundleID = "io.github.eschouten.ai-detector"
        // One numbering across releases and previews (<run>.0.0), as 1.0's: what its updater compares.
        packageBuildVersion = System.getenv("AIDETECTOR_BUILD_VERSION") ?: version
        minimumSystemVersion = "14.0"
        infoPlist {
          // 1.0's Sparkle checks that its update carries the release key too.
          val key = System.getenv("AIDETECTOR_UPDATE_KEY")?.let { "<key>SUPublicEDKey</key><string>$it</string>" }.orEmpty()
          extraKeysRawXml = """
            <key>NSLocalNetworkUsageDescription</key>
            <string>AI Detector connects to cameras on your local network to watch them and record what happens.</string>
            $key
          """
        }
      }
      windows { iconFile.set(project.file("icons/app.ico")) }
      linux {
        packageName = "ai-detector"
        iconFile.set(project.file("src/commonMain/composeResources/files/icon.png"))
      }
    }
  }
}

val appWeb by tasks.registering(Sync::class) {
  from(tasks.named("wasmJsBrowserDistribution"))
  into(layout.buildDirectory.dir("app-resources/common/app-web"))
}
tasks.matching { it.name == "prepareAppResources" }.configureEach { dependsOn(appWeb) }

// The test of the words: each language has every text, with the same blanks.
tasks.withType<Test>().configureEach {
  systemProperty("words", projectDir.resolve("src/commonMain/composeResources/files/words").path)
  // The signed feed the release tools (distribution/release_signatures.py) test against too.
  systemProperty("signedUpdate", rootDir.resolve("../distribution/fixtures/signed-update.json").path)
}

if (findProject(":androidApp") != null) apply(from = "android.gradle")
