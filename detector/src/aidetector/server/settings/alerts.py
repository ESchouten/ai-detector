"""Changes to who is told of a detection, and to the AI connections."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping

from aidetector.configuration.detectors import DetectorConfig
from aidetector.configuration.services import (
    AiConnectionConfig,
    AlarmConfig,
    RecipientConfig,
)
from aidetector.server.problems import Problem, gone
from aidetector.server.settings.detectors import alerting, alerts, telling
from aidetector.server.settings.following import (
    asked_through,
    brought_for,
    look_as_preset,
)
from aidetector.server.settings.model import (
    Settings,
    called,
    changed,
    new_id,
    without,
)
from aidetector.server.settings.presets import PresetDetector


def _each(
    settings: Settings, change: Callable[[str, DetectorConfig], DetectorConfig]
) -> Settings:
    detectors = {id: change(id, d) for id, d in settings.detectors.items()}
    return settings.having(detectors=detectors)


def _existing(settings: Settings, detectors: Collection[str]) -> None:
    if set(detectors) - settings.detectors.keys():
        raise gone("detector_gone")


# ---- Telegram ---------------------------------------------------------------------------


def _chat(recipient: RecipientConfig) -> tuple[str, str]:
    return recipient.token, recipient.chat


def save_recipient(
    settings: Settings,
    id: str | None,
    recipient: RecipientConfig,
    detectors: Collection[str] | None,
    received: bool,
    presets: Mapping[str, PresetDetector],
) -> tuple[Settings, str]:
    """`detectors` alert this recipient from now on; None leaves that as it is.
    `received` says that a person saw the test message arrive, which a new chat
    needs."""
    saved = settings.recipients
    if id is not None and id not in saved:
        raise gone("recipient_gone")
    if not received and (id is None or _chat(saved[id]) != _chat(recipient)):
        raise Problem("confirm_test_alert")
    for other in without(saved, [id] if id else []).values():
        if called(other) == called(recipient) or _chat(other) == _chat(recipient):
            raise Problem("recipient_exists", status=409)
    chosen = id or new_id("recipient", saved)
    settings = settings.having(recipients={**saved, chosen: recipient})
    if detectors is None:
        return settings, chosen
    _existing(settings, detectors)

    def alerted(id: str, detector: DetectorConfig) -> DetectorConfig:
        if alerts(detector, chosen) == (id in detectors):
            return detector
        others = [
            alert.recipient
            for alert in detector.exporters.telegram
            if alert.recipient != chosen
        ]
        told = [*others, chosen] if id in detectors else others
        return look_as_preset(alerting(detector, told), presets)

    return _each(settings, alerted), chosen


def remove_recipient(settings: Settings, id: str) -> Settings:
    if id not in settings.recipients:
        raise gone("recipient_gone")

    def silent(_: str, detector: DetectorConfig) -> DetectorConfig:
        told = [alert.recipient for alert in detector.exporters.telegram]
        return alerting(detector, [other for other in told if other != id])

    left = settings.having(recipients=without(settings.recipients, [id]))
    return _each(left, silent)


# ---- the phone alarm --------------------------------------------------------------------


def save_alarm(
    settings: Settings, topic: str, outages: bool, detectors: Collection[str]
) -> Settings:
    """The phone alarm, which these detectors ring."""
    _existing(settings, detectors)
    settings = settings.having(alarm=AlarmConfig(topic=topic, outages=outages))
    return _each(settings, lambda id, d: telling(d, alarm=id in detectors))


def remove_alarm(settings: Settings) -> Settings:
    silent = _each(settings, lambda _, d: telling(d, alarm=False))
    return silent.having(alarm=None)


# ---- phones that have the app -----------------------------------------------------------


def save_app(settings: Settings, detectors: Collection[str]) -> Settings:
    """These detectors alert the phones that have the app."""
    _existing(settings, detectors)
    return _each(settings, lambda id, d: telling(d, app=id in detectors))


def begin_app(settings: Settings) -> Settings:
    """For the first of these phones: every detector that detects something
    alerts it, unless a person chose which ones do."""
    if any(detector.exporters.app for detector in settings.detectors.values()):
        return settings
    return save_app(
        settings, [id for id in settings.detectors if not brought_for(settings, id)]
    )


# ---- AI connections ---------------------------------------------------------------------

GOOGLE_MODELS = (
    "gemini/gemini-decision-2",
    "gemini/gemini-helium",
    "gemini/gemini-4-hydrogen",
    "gemini/gemini-3.8-flash",
    "gemini/gemini-3.6-flash",
    "gemini/gemini-3.5-flash-lite",
    "gemini/gemini-3.1-flash-lite",
)
"""Google's models with a free limit of their own, best first."""
_FORMER_GOOGLE_MODELS = (
    "gemini/gemini-3.8-flash",
    "gemini/gemini-3.7-flash",
    "gemini/gemini-3.6-flash",
    "gemini/gemini-3.5-flash",
    "gemini/gemini-3.5-flash-lite",
    "gemini/gemini-3.1-flash-lite",
)
"""What `GOOGLE_MODELS` was in version 1.0."""


def renew_models(settings: Settings) -> Settings:
    """Connections that still have the former models of Google go on with the
    present ones; whoever chose others keeps those."""
    return settings.having(
        ai_connections={
            id: changed(connection, model=GOOGLE_MODELS)
            if connection.model == _FORMER_GOOGLE_MODELS
            else connection
            for id, connection in settings.ai_connections.items()
        }
    )


def save_connection(
    settings: Settings, id: str | None, connection: AiConnectionConfig
) -> tuple[Settings, str]:
    saved = settings.ai_connections
    if id is not None and id not in saved:
        raise gone("connection_gone")
    if called(connection) in map(called, without(saved, [id] if id else []).values()):
        raise Problem("connection_name_taken", status=409)
    chosen = id or new_id("connection", saved)
    settings = settings.having(ai_connections={**saved, chosen: connection})
    if saved:
        return settings, chosen

    def asked(_: str, detector: DetectorConfig) -> DetectorConfig:
        """Until there was a connection, the question of a preset waited for one."""
        questions = asked_through(detector.vlm, chosen)
        return changed(detector, vlm=questions)

    return _each(settings, asked), chosen


def remove_connection(settings: Settings, id: str) -> Settings:
    """The questions that were asked through it wait for another."""
    if id not in settings.ai_connections:
        raise gone("connection_gone")

    def waiting(_: str, detector: DetectorConfig) -> DetectorConfig:
        questions = tuple(
            changed(question, connection=None)
            if question.connection == id
            else question
            for question in detector.vlm
        )
        return changed(detector, vlm=questions)

    left = settings.having(ai_connections=without(settings.ai_connections, [id]))
    return _each(left, waiting)
