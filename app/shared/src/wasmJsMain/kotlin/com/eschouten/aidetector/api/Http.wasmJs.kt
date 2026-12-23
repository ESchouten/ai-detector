package com.eschouten.aidetector.api

import io.ktor.client.HttpClient
import io.ktor.client.engine.js.Js

actual fun httpClient(): HttpClient = HttpClient(Js)
