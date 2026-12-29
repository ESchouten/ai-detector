// What the server's codes mean to a person, and what to do about it.
package com.eschouten.aidetector.texts

import com.eschouten.aidetector.api.Problem
import com.eschouten.aidetector.api.Status
import com.eschouten.aidetector.api.Trouble

fun words(trouble: Trouble): String = words(Problem(trouble))

fun words(problem: Problem): String {
  fun its(name: String) = problem.params[name]?.content ?: "?"
  return when (problem.code) {
    Problem.NO_CONNECTION -> t("AI Detector does not respond. Is its computer on, and on the same network as this device?")
    Problem.NOT_SAVED -> t("The file could not be saved there.")
    Problem.NOT_SCANNED -> t("This device cannot scan it now. Fill in the address and the code.")
    Problem.NOT_UPDATED -> t("The phone did not take the new version. Remove this app and install it again from AI Detector on the computer.")
    Problem.ALERTS_NOT_ALLOWED -> t("This phone does not let AI Detector show alerts. Turn on its notifications in the settings of the phone.")
    Problem.NO_PUSH -> t("Alerts cannot reach this phone. It needs the internet and Google Play services.")
    Problem.PAIR_FIRST -> t("This device may not open AI Detector yet. Connect it with a code first.")
    "this_computer_only" -> t("This can only be done on the computer of AI Detector itself.")
    "pairing_wrong_code" -> t("That is not the code. Check it again.")
    "pairing_expired" -> t("That code is no longer valid. Make a new one on the computer of AI Detector.")
    "too_many_devices" -> t("The maximum number of devices is connected. Remove one first.")

    Problem.SETTINGS_DAMAGED ->
      if ("detail" in problem.params) t("In {file}, this is not right: {detail}", "file" to its("file"), "detail" to its("detail"))
      else t("The settings file is damaged: {file}", "file" to its("file"))
    Problem.SETTINGS_MISSING -> t("The settings file is missing.")
    "settings_changed_meanwhile" -> t("The settings were changed elsewhere in the meantime. Open them again to continue.")
    "invalid_settings" -> t("These settings are not right: {detail}", "detail" to its("detail"))
    "no_valid_settings" -> t("There are no earlier settings to go back to.")
    "not_a_backup" -> t("This is not a backup of AI Detector.")
    "invalid_preset" -> t("The preset {file} is not right: {detail}", "file" to its("file"), "detail" to its("detail"))
    "unreadable_presets" -> t("The folder with your own presets cannot be read: {folder}", "folder" to its("folder"))
    "preset_gone" -> t("This preset no longer exists.")
    "model_unavailable" -> t("The model for this cannot be downloaded now. Is the computer of AI Detector on the internet?")
    "name_needed" -> t("Give it a name.")

    "camera_gone" -> t("This camera no longer exists.")
    "camera_address_invalid" -> t("This is not the address of a camera. Examples are 192.168.1.20 and rtsp://192.168.1.20/stream.")
    "camera_login_in_address" -> t("Leave the user name and password out of the address, and fill them in below it.")
    "camera_login_refused" -> t("The camera refuses this user name or password.")
    "camera_no_answer" -> t("The camera does not answer. Is it on, and is this its address?")
    "camera_no_stream" -> t("The camera answers, but gives no video.")
    "camera_no_stream_address" -> t("The camera does not say where its video is. Fill in the address of the stream, which is in its manual or app.")
    "camera_stream_invalid", "camera_stream_unsupported" -> t("The video of this camera cannot be read. Choose H.264 in the settings of the camera itself.")
    "camera_not_connected" -> t("The connection with the camera failed.")
    "camera_channel_gone" -> t("The camera no longer has that channel.")
    Problem.CAMERA_CHECK_AGAIN, "camera_check_gone" -> t("Look at the picture of the camera again before saving it.")
    "camera_check_slow" -> t("The camera took too long to send a picture.")
    "camera_check_no_space" -> t("The disk of the computer is full.")
    "camera_software_missing" -> t("A part of AI Detector that reads cameras is missing. Install AI Detector again.")
    "camera_name_taken" -> t("There already is a camera with this name.")
    "camera_saved_already" -> t("This camera was already added.")

    "detector_gone" -> t("This detector no longer exists.")
    "detector_name_taken" -> t("There already is a detector with this name.")
    "detector_of_identities" -> t("This detector belongs to recognition. Change or stop it there.")
    "choose_a_camera" -> t("Choose a camera.")
    "choose_a_preset", "choose_what_to_look_for" -> t("Choose what to look for.")
    "nothing_to_monitor" -> t("Nothing was chosen to look for yet.")
    "pause_first" -> t("Pause watching first.")

    "recipient_gone" -> t("This chat no longer exists.")
    "recipient_exists" -> t("Alerts already go to this chat, or to one with this name.")
    "confirm_test_alert" -> t("Send a test message, and say that it arrived.")
    "telegram_token_invalid" -> t("Telegram does not know this token. Copy it again from BotFather.")
    "telegram_refused" -> t("Telegram refused this: {description}", "description" to its("description"))
    "telegram_unreachable" -> t("Telegram cannot be reached. Is the computer of AI Detector on the internet?")
    "telegram_unexpected" -> t("Telegram gave an unknown answer. Try again later.")
    "telegram_in_use" -> t("Another program reads the messages of this bot. Make a separate bot for AI Detector.")
    "telegram_webhook" -> t("This bot belongs to another service. Make a separate bot for AI Detector.")
    "telegram_pairing_gone" -> t("The link was not opened in time. Start again.")
    "push_refused" -> t("Alerts to this phone were refused. Try again later.")
    "push_unreachable" -> t("Phones cannot be alerted now. Is the computer of AI Detector on the internet?")
    "ntfy_refused" -> t("The alarm was refused by ntfy ({answer}). Try again later.", "answer" to its("answer"))
    "ntfy_unreachable" -> t("The alarm could not be sent. Is the computer of AI Detector on the internet?")

    "connection_gone" -> t("This AI service no longer exists.")
    "connection_name_taken" -> t("There already is an AI service with this name.")
    "ai_key" -> t("The AI service refuses the key.")
    "ai_forbidden" -> t("This key may not use that model.")
    "ai_missing" -> t("The AI service does not know that model, or is not at that address.")
    "ai_limit" -> t("The credit or limit of this key is used up.")
    "ai_rejected" -> t("The AI service does not accept the question. Can this model look at pictures?")
    "ai_busy" -> t("The AI service is not available now. Try again later.")
    "ai_late" -> t("The AI did not answer in time.")
    "ai_unreachable" -> t("The AI service cannot be reached. Is the computer of AI Detector on the internet?")
    "ai_answer" -> t("The AI gave no usable answer. Another model may do better.")
    "ai_media" -> t("The test picture could not be made.")
    "ai_invalid" -> t("The settings of this AI service are not complete.")

    Problem.RECORDING_GONE -> t("This recording no longer exists.")
    "no_recordings" -> t("There are no recordings to save.")
    "recordings_changed" -> t("The recordings have changed in the meantime. Check again what is removed.")
    "date_in_future" -> t("Choose a day in the past.")
    "kind_gone" -> t("Recognition is off.")
    "sighting_gone" -> t("These pictures no longer exist.")
    "map_gone" -> t("The map is no longer available.")
    "nobody_named" -> t("Nobody has a name yet.")
    "no_reader" -> t("There is nothing available here to read the numbers with.")

    "nvidia_files_missing" -> t("A part of AI Detector for NVIDIA cards is missing. Install AI Detector again.")
    "nvidia_not_prepared" -> t("The software for the NVIDIA card could not be prepared.")
    "detector_stopped" -> t("The detector stopped unexpectedly ({exit}).", "exit" to its("exit"))
    "detector_stop_forced" -> t("The detector did not respond and was forced to stop.")
    "detector_stop_failed" -> t("The detector did not stop properly ({exit}). Its last recording may be missing.", "exit" to its("exit"))
    "detector_not_ready" -> t("The detector could not get ready.")
    "detector_failed" -> t("The detector could not be started ({detail}).", "detail" to its("detail"))
    "model_refused" -> t("The model cannot be downloaded: its server refuses it ({detail}).", "detail" to its("detail"))
    "model_untrusted" -> t("The model cannot be downloaded safely. Are the date and time of the computer right?")
    "model_unreachable" -> t("The model cannot be downloaded. Is the computer of AI Detector on the internet?")
    "model_missing" -> t("A model from the settings is not on the computer.")
    else -> t("An unexpected error occurred ({detail}).", "detail" to (problem.params["detail"]?.content ?: problem.code))
  }
}

/** What is being made ready. */
fun step(step: String): String = when (step) {
  "checking_hardware" -> t("Checking what this computer can do")
  "loading_hardware" -> t("Starting the graphics card")
  "downloading_model" -> t("Downloading the model")
  "converting_model" -> t("Preparing the model for this computer, which is needed once")
  "building_engine" -> t("Speeding up the model for this graphics card, which takes several minutes, once")
  "opening_model" -> t("Opening the model")
  "nvidia_download" -> t("Downloading the software for the NVIDIA card, which takes a while, once")
  "nvidia_check" -> t("Testing the NVIDIA card")
  "nvidia_clean" -> t("Removing the software for the NVIDIA card that an earlier version used")
  else -> t("Getting ready")
}

/** What it does without. */
fun notice(notice: String): String = when (notice) {
  "no_directml" -> t("The graphics card cannot be used, so detection is slower.")
  Status.OLD_DRIVER -> t("The NVIDIA driver of the computer is too old to use its card fully. Install the newest one from nvidia.com.")
  "no_downloaded_acceleration" -> t("Part of the software for the graphics card could not be prepared. Detection continues with what Windows has.")
  else -> t("Detection runs on the processor, which is slower.")
}

/** Why a camera gives no pictures. */
fun offline(reason: String?): String = when (reason) {
  "disconnected" -> t("The connection was lost. Connecting again…")
  "no_pictures" -> t("It sends no pictures. Connecting again…")
  else -> t("It does not respond. Connecting again…")
}
