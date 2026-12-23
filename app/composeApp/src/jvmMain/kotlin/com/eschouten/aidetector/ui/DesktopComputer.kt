package com.eschouten.aidetector.ui

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow

/** Opening at sign-in and the app's updates, for Settings > This computer. */
class DesktopComputer(override val updates: Updates?) : Computer {
  private val _openAtLogin = MutableStateFlow(SignIn.isSet())
  override val openAtLogin: StateFlow<Boolean> = _openAtLogin

  override fun openAtLogin(on: Boolean) {
    SignIn.set(on)
    _openAtLogin.value = SignIn.isSet()
  }
}
