// The UI, one code base for the desktop, the browser (wasm), Android and iPhone. The desktop app
// starts the server on its computer; the browser's page is served by that server.
import org.jetbrains.compose.desktop.application.dsl.TargetFormat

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

compose.desktop {
  application {
    mainClass = "com.eschouten.aidetector.ui.MainKt"
    nativeDistributions {
      packageName = "AI Detector"
      linux { packageName = "ai-detector" }
      modules("java.net.http", "jdk.unsupported")
      targetFormats(TargetFormat.Deb)
      packageVersion = (rootProject.extra["appVersion"] as String).let { if (it.startsWith("0.")) "1.0.0" else it }
    }
  }
}

// The test of the words: each language has every text, with the same blanks.
tasks.withType<Test>().configureEach { systemProperty("words", projectDir.resolve("src/commonMain/composeResources/files/words").path) }

if (findProject(":androidApp") != null) apply(from = "android.gradle")
