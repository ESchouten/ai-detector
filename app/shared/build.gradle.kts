// Everything of the app but the drawing: the API's words and who answers them, and the state of
// each screen. The UI (composeApp) only draws what this says and calls what a tap does.
plugins {
  id("org.jetbrains.kotlin.multiplatform")
  id("org.jetbrains.kotlin.plugin.serialization")
}

kotlin {
  jvm { compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) } }
  @OptIn(org.jetbrains.kotlin.gradle.ExperimentalWasmDsl::class)
  wasmJs { browser() }
  iosArm64()
  iosSimulatorArm64()
  compilerOptions { optIn.add("kotlinx.serialization.ExperimentalSerializationApi") }

  val ktor = "3.6.1"
  sourceSets {
    commonMain.dependencies {
      api("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.11.0")
      api("org.jetbrains.kotlinx:kotlinx-serialization-json:1.12.0")
      api("org.jetbrains.kotlinx:kotlinx-datetime:0.7.1")
      implementation("io.ktor:ktor-client-core:$ktor")
      implementation("io.ktor:ktor-client-websockets:$ktor")
    }
    commonTest.dependencies {
      implementation(kotlin("test"))
      implementation("org.jetbrains.kotlinx:kotlinx-coroutines-test:1.11.0")
      implementation("io.ktor:ktor-client-mock:$ktor")
    }
    jvmMain.dependencies { implementation("io.ktor:ktor-client-cio:$ktor") }
    iosMain.dependencies { implementation("io.ktor:ktor-client-darwin:$ktor") }
    wasmJsMain.dependencies {
      implementation("io.ktor:ktor-client-js:$ktor")
      implementation("org.jetbrains.kotlinx:kotlinx-browser:0.5.0")
    }
  }
}

// The API's description, which the types are checked against (ApiSchemaTest).
tasks.withType<Test>().configureEach { systemProperty("apiSchema", rootDir.resolve("../config/api.schema.json").path) }

if (findProject(":androidApp") != null) apply(from = "android.gradle")
