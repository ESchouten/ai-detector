package com.eschouten.aidetector.screens

import kotlin.test.Test
import kotlin.test.assertEquals

class CamerasTest {
  @Test
  fun aLoginThatStandsInTheAddressIsReadAndNeverShown() {
    val stream = "rtsp://admin:p%40ss:1@192.168.1.20:554/live/1"
    assertEquals(Login("admin", "p@ss:1"), loginOf(stream))
    assertEquals("rtsp://192.168.1.20:554/live/1", withoutLogin(stream))
    assertEquals("192.168.1.20", hostOf(stream))
    // As a person types it: without a scheme, or with a sign that is no code.
    assertEquals(Login("admin", "100%"), loginOf("admin:100%@192.168.1.20"))
    assertEquals("192.168.1.20", withoutLogin("admin:100%@192.168.1.20"))
  }

  @Test
  fun anAddressWithoutALoginStaysAsItIs() {
    for (address in listOf("192.168.1.20", "http://192.168.1.20/onvif/device_service", "rtsp://[fe80::1]:554/a@b")) {
      assertEquals(Login(), loginOf(address))
      assertEquals(address, withoutLogin(address))
    }
    assertEquals("[fe80::1]:554", hostOf("rtsp://[fe80::1]:554/a@b"))
  }

  @Test
  fun whatIsAddedGetsANameOfItsOwn() {
    assertEquals("Barn", free("Barn", listOf("Pen")))
    assertEquals("Barn 3", free("Barn", listOf("Barn", "Barn 2")))
  }
}
