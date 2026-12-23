package com.eschouten.aidetector.api

import io.ktor.client.HttpClient
import io.ktor.client.engine.darwin.Darwin

actual fun httpClient(): HttpClient = HttpClient(Darwin)
