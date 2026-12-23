package com.eschouten.aidetector.ui

import androidx.compose.runtime.Composable
import com.eschouten.aidetector.api.ApiProblem
import com.eschouten.aidetector.api.Trouble
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.jsonPrimitive

/** What the server refused or what went wrong, in the person's words, by its code. */
@Composable
fun problemText(problem: ApiProblem): String = problemText(problem.code, problem.params)

@Composable
fun troubleText(trouble: Trouble): String = problemText(trouble.code, trouble.params)

@Composable
fun problemText(code: String, params: Map<String, JsonElement>): String {
  val p = { name: String -> params[name]?.jsonPrimitive?.content.orEmpty() }
  return when (code) {
    "unreachable" -> w("problem.unreachable", "The detector's computer does not answer. Is it on, and on this network?")
    "unexpected_answer" -> w("problem.unexpected_answer", "The detector answered in a way this app does not know. Update the app and the detector to the same version.")
    "pair_first" -> w("problem.pair_first", "This device is not paired with the detector yet.")
    "this_computer_only" -> w("problem.this_computer_only", "Only the computer the detector runs on can do this.")
    "pairing_wrong_code" -> w("problem.pairing_wrong_code", "That code is not right, or no longer valid. Make a new one on the detector's computer.")
    "pairing_expired" -> w("problem.pairing_expired", "That code has expired. Make a new one on the detector's computer.")
    "too_many_devices" -> w("problem.too_many_devices", "Too many devices are paired. Remove one you no longer use first.")
    "settings_changed_meanwhile" -> w("problem.settings_changed_meanwhile", "The settings were changed on another device meanwhile. Open them again to see those changes.")
    "settings_missing" -> w("problem.settings_missing", "The settings file is gone.")
    "settings_damaged", "settings_invalid" -> w("problem.settings_damaged", "The settings cannot be read: {detail}", "detail" to p("detail"))
    "invalid_settings" -> w("problem.invalid_settings", "These settings are not valid: {detail}", "detail" to p("detail"))
    "invalid_old_settings" -> w("problem.invalid_old_settings", "These settings of version 1.0 cannot be converted ({file}).", "file" to p("file"))
    "no_valid_settings" -> w("problem.no_valid_settings", "There are no earlier valid settings to go back to.")
    "not_a_backup" -> w("problem.not_a_backup", "That file is not a backup of AI Detector.")
    "camera_gone" -> w("problem.camera_gone", "That camera no longer exists; perhaps it was removed on another device.")
    "detector_gone" -> w("problem.detector_gone", "That detector no longer exists; perhaps it was removed on another device.")
    "recipient_gone" -> w("problem.recipient_gone", "That recipient no longer exists.")
    "connection_gone" -> w("problem.connection_gone", "That AI connection no longer exists.")
    "recording_gone" -> w("problem.recording_gone", "That recording no longer exists.")
    "sighting_gone" -> w("problem.sighting_gone", "Those pictures no longer exist: the detector tidied them away.")
    "check_gone" -> w("problem.check_gone", "Check the camera again: that check has expired.")
    "map_gone" -> w("problem.map_gone", "That map is no longer there.")
    "kind_gone" -> w("problem.kind_gone", "These individuals are no longer followed.")
    "preset_gone" -> w("problem.preset_gone", "That preset is no longer there.")
    "camera_address_invalid" -> w("problem.camera_address_invalid", "That is not a camera address. It looks like rtsp://192.168.1.20:554/stream.")
    "camera_login_in_address" -> w("problem.camera_login_in_address", "Give the login separately, not in the address.")
    "camera_login_refused" -> w("problem.camera_login_refused", "The camera refuses this user name or password.")
    "camera_no_answer" -> w("problem.camera_no_answer", "The camera does not answer at this address.")
    "camera_no_stream" -> w("problem.camera_no_stream", "The camera answers but sends no video.")
    "camera_no_stream_address" -> w("problem.camera_no_stream_address", "The camera does not say where its video is. Give the stream address yourself.")
    "camera_stream_invalid" -> w("problem.camera_stream_invalid", "The camera's video cannot be read.")
    "camera_stream_unsupported" -> w("problem.camera_stream_unsupported", "The camera's video is in a form that cannot be read.")
    "camera_not_connected" -> w("problem.camera_not_connected", "Connect to the camera first.")
    "camera_channel_gone" -> w("problem.camera_channel_gone", "That channel of the camera is no longer there.")
    "camera_check_again" -> w("problem.camera_check_again", "Check the camera again: its address changed.")
    "camera_check_no_space" -> w("problem.camera_check_no_space", "The detector's computer has no room left for the camera's picture.")
    "camera_check_slow" -> w("problem.camera_check_slow", "The camera took too long to send a picture.")
    "camera_software_missing" -> w("problem.camera_software_missing", "A part of AI Detector that reads cameras is missing. Install it again.")
    "camera_name_taken" -> w("problem.camera_name_taken", "Another camera already has that name.")
    "camera_saved_already" -> w("problem.camera_saved_already", "That camera is saved already, as {name}.", "name" to p("name"))
    "choose_a_camera" -> w("problem.choose_a_camera", "Choose at least one camera.")
    "detector_name_taken" -> w("problem.detector_name_taken", "Another detector already has that name.")
    "detector_of_identities" -> w("problem.detector_of_identities", "This detector belongs to recognising individuals: change it there.")
    "nothing_to_monitor" -> w("problem.nothing_to_monitor", "There is nothing to monitor yet: add a camera and say what to detect.")
    "pause_first" -> w("problem.pause_first", "Pause monitoring first.")
    "model_unavailable" -> w("problem.model_unavailable", "The model cannot be downloaded right now. Is the detector's computer on the internet?")
    "invalid_preset" -> w("problem.invalid_preset", "The preset file {file} is not valid: {detail}", "file" to p("file"), "detail" to p("detail"))
    "unreadable_presets" -> w("problem.unreadable_presets", "The presets cannot be read.")
    "confirm_test_alert" -> w("problem.confirm_test_alert", "Say that the test alert arrived first.")
    "recipient_exists" -> w("problem.recipient_exists", "Alerts already go to this chat, or to one with this name.")
    "telegram_token_invalid" -> w("problem.telegram_token_invalid", "Telegram does not know this bot token. Copy it again from BotFather.")
    "telegram_unreachable" -> w("problem.telegram_unreachable", "Telegram cannot be reached. Is the detector's computer on the internet?")
    "telegram_busy" -> w("problem.telegram_busy", "Another pairing with this bot is going on. Wait a moment.")
    "telegram_in_use" -> w("problem.telegram_in_use", "This bot is used by another program, which reads its messages first.")
    "telegram_webhook" -> w("problem.telegram_webhook", "This bot sends its messages to a website. Use a bot of its own for AI Detector.")
    "telegram_pairing_expired" -> w("problem.telegram_pairing_expired", "The pairing took too long. Start again.")
    "telegram_unexpected" -> w("problem.telegram_unexpected", "Telegram answered unexpectedly. Try again.")
    "alarm_not_set_up" -> w("problem.alarm_not_set_up", "Set up the phone alarm first.")
    "ntfy_refused" -> w("problem.ntfy_refused", "ntfy refused the alarm ({status}).", "status" to p("status_code"))
    "ntfy_unreachable" -> w("problem.ntfy_unreachable", "ntfy cannot be reached. Is the detector's computer on the internet?")
    "connection_name_taken" -> w("problem.connection_name_taken", "Another AI connection already has that name.")
    "connection_in_use" -> w("problem.connection_in_use", "Detectors still ask through this connection.")
    "ai_late" -> w("problem.ai_late", "The AI did not answer in time.")
    "ai_key" -> w("problem.ai_key", "The AI service refuses this key.")
    "ai_forbidden" -> w("problem.ai_forbidden", "This key may not use that model.")
    "ai_missing" -> w("problem.ai_missing", "The AI service does not know that model or address.")
    "ai_limit" -> w("problem.ai_limit", "The usage limit of this key is reached.")
    "ai_rejected" -> w("problem.ai_rejected", "The AI service rejected the question.")
    "ai_busy" -> w("problem.ai_busy", "The AI service is not available now.")
    "ai_unreachable" -> w("problem.ai_unreachable", "The AI service cannot be reached.")
    "ai_answer" -> w("problem.ai_answer", "The AI answered, but not in the form asked for.")
    "ai_invalid" -> w("problem.ai_invalid", "This connection is not complete.")
    "invalid_category", "no_recordings" -> w("problem.no_recordings", "There are no recordings to download.")
    "date_in_future" -> w("problem.date_in_future", "That day has not come yet.")
    "dates_reversed" -> w("problem.dates_reversed", "The first day comes after the last.")
    "recordings_changed" -> w("problem.recordings_changed", "Recordings changed meanwhile. Look again before removing.")
    "name_missing" -> w("problem.name_missing", "Give a name.")
    "none_named" -> w("problem.none_named", "No individual has this name.")
    "no_reader" -> w("problem.no_reader", "These individuals have no reader.")
    "nvidia_driver_old" -> w("problem.nvidia_driver_old", "The NVIDIA driver ({driver}) is too old. Update it to version 580 or newer.", "driver" to p("driver"))
    "nvidia_files_missing" -> w("problem.nvidia_files_missing", "A part of AI Detector for NVIDIA cards is missing. Install it again.")
    "nvidia_not_prepared" -> w("problem.nvidia_not_prepared", "NVIDIA acceleration could not be prepared.")
    "detector_stopped" -> w("problem.detector_stopped", "The detector stopped unexpectedly (code {exit}).", "exit" to p("exit"))
    "detector_stop_failed", "detector_stop_forced" -> w("problem.detector_stop_failed", "The detector did not stop by itself and was stopped.")
    "detector_failed" -> w("problem.detector_failed", "The detector failed ({detail}).", "detail" to p("detail"))
    else -> when {
      code.startsWith("model:") -> reasonText(code.removePrefix("model:")) + p("detail").let { if (it.isEmpty()) "" else " ($it)" }
      else -> w("problem.other", "Something went wrong ({code}).", "code" to code)
    }
  }
}

/** A reason of the detector's: what it prepares, or why something cannot be. */
@Composable
fun reasonText(reason: String): String = when (reason) {
  "checking_hardware" -> w("reason.checking_hardware", "Checking this computer's hardware")
  "loading_hardware" -> w("reason.loading_hardware", "Loading the hardware acceleration")
  "downloading_model" -> w("reason.downloading_model", "Downloading the model")
  "converting_model" -> w("reason.converting_model", "Preparing the model for this computer")
  "building_engine" -> w("reason.building_engine", "Building the model for this graphics card; the first time takes a while")
  "opening_model" -> w("reason.opening_model", "Opening the model")
  "model_refused" -> w("reason.model_refused", "The model's server refuses to give it")
  "model_untrusted" -> w("reason.model_untrusted", "The model's server is not the one it says it is")
  "model_unreachable" -> w("reason.model_unreachable", "The model cannot be downloaded: no internet?")
  "model_missing" -> w("reason.model_missing", "The model file is not there")
  "no_directml" -> w("reason.no_directml", "Detecting without DirectML acceleration")
  "no_downloaded_acceleration" -> w("reason.no_downloaded_acceleration", "Detecting without the downloaded acceleration")
  "no_acceleration" -> w("reason.no_acceleration", "Detecting without acceleration, slower")
  "unreachable" -> w("reason.unreachable", "The camera does not answer")
  "disconnected" -> w("reason.disconnected", "The camera's connection was broken")
  "no_frames" -> w("reason.no_frames", "No pictures for a while")
  "nvidia_download" -> w("reason.nvidia_download", "Downloading NVIDIA acceleration, once")
  "nvidia_check" -> w("reason.nvidia_check", "Checking NVIDIA acceleration")
  "tensorrt_download" -> w("reason.tensorrt_download", "Downloading TensorRT, once")
  else -> reason
}
