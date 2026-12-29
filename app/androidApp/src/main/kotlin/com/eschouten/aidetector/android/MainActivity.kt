package com.eschouten.aidetector.android

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import com.eschouten.aidetector.PhoneApp

class MainActivity : ComponentActivity() {
  override fun onCreate(savedInstanceState: Bundle?) {
    enableEdgeToEdge()
    super.onCreate(savedInstanceState)
    val phone = AndroidPhone(this)
    if (savedInstanceState == null) phone.show(intent)
    addOnNewIntentListener(phone::show)
    setContent { PhoneApp(phone) }
  }
}
