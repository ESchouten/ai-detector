"""What goes wrong for a person: a code, which the app puts into words."""

from __future__ import annotations

from typing import Literal

Code = Literal[
    # This device.
    "pair_first",
    "pairing_expired",
    "pairing_wrong_code",
    "this_computer_only",
    "too_many_devices",
    # The settings.
    "invalid_preset",
    "invalid_settings",
    "model_unavailable",
    "name_needed",
    "no_valid_settings",
    "not_a_backup",
    "preset_gone",
    "settings_changed_meanwhile",
    "settings_damaged",
    "settings_missing",
    "unreadable_presets",
    # Cameras.
    "camera_address_invalid",
    "camera_channel_gone",
    "camera_check_again",
    "camera_check_gone",
    "camera_check_no_space",
    "camera_check_slow",
    "camera_gone",
    "camera_login_in_address",
    "camera_login_refused",
    "camera_name_taken",
    "camera_no_answer",
    "camera_no_stream",
    "camera_no_stream_address",
    "camera_not_connected",
    "camera_saved_already",
    "camera_software_missing",
    "camera_stream_invalid",
    "camera_stream_unsupported",
    # Detectors.
    "choose_a_camera",
    "choose_a_preset",
    "choose_what_to_look_for",
    "detector_gone",
    "detector_name_taken",
    "detector_of_identities",
    "nothing_to_monitor",
    "pause_first",
    # Who is told.
    "confirm_test_alert",
    "ntfy_refused",
    "ntfy_unreachable",
    "push_refused",
    "push_unreachable",
    "recipient_exists",
    "recipient_gone",
    "telegram_in_use",
    "telegram_pairing_gone",
    "telegram_refused",
    "telegram_token_invalid",
    "telegram_unexpected",
    "telegram_unreachable",
    "telegram_webhook",
    # An AI service. All but the first three are a Failure of the detector.
    "connection_gone",
    "connection_name_taken",
    "ai_invalid",
    "ai_answer",
    "ai_busy",
    "ai_forbidden",
    "ai_key",
    "ai_late",
    "ai_limit",
    "ai_media",
    "ai_missing",
    "ai_rejected",
    "ai_unreachable",
    # Recordings and individuals.
    "date_in_future",
    "kind_gone",
    "map_gone",
    "no_reader",
    "no_recordings",
    "nobody_named",
    "recording_gone",
    "recordings_changed",
    "sighting_gone",
    # Watching.
    "detector_failed",
    "detector_not_ready",
    "detector_stop_failed",
    "detector_stop_forced",
    "detector_stopped",
    "model_missing",
    "model_refused",
    "model_unreachable",
    "model_untrusted",
    "nvidia_files_missing",
    "nvidia_not_prepared",
]


class Problem(Exception):
    """Something a person can do something about.

    Who finds it raises it, and nobody on the way catches it: the API answers
    with the code and what its words need. Everything else is a fault, which
    is logged.
    """

    def __init__(
        self,
        code: Code,
        status: Literal[400, 401, 403, 404, 409, 503] = 400,
        **params: str | int | float | None,
    ):
        super().__init__(code)
        self.code: Code = code
        self.status = status
        self.params = {
            name: value for name, value in params.items() if value is not None
        }

    def __repr__(self) -> str:
        return f"Problem({self.code!r}, {self.params!r})"


def gone(code: Code) -> Problem:
    """What a person changes is no longer there, perhaps by another device."""
    return Problem(code, status=404)
