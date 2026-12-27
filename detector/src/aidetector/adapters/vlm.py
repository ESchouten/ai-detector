"""Ask AI models about an event: whether it shows what a detector looks for."""

import logging
from datetime import datetime
from pathlib import Path
from time import sleep

import numpy as np
from pydantic import ValidationError

from aidetector.adapters.ai import JPEG, MP4, Failure, Media, NoAnswer, ask
from aidetector.adapters.media import MediaError
from aidetector.adapters.media.event_media import EventMedia
from aidetector.application.ports import ValidationUnavailable
from aidetector.configuration.detectors import VLMConfig
from aidetector.configuration.services import AiConnectionConfig
from aidetector.domain.models import (
    DetectionEvent,
    Observation,
    ValidationResult,
    ValidationStatus,
)

logger = logging.getLogger(__name__)


class VlmUnavailable(ValidationUnavailable):
    """No model answered, for these reasons."""

    def __init__(self, failures: list[Failure]):
        self.failures = tuple(dict.fromkeys(failures))
        super().__init__(f"No AI model answered: {', '.join(self.failures)}")


type Asked = tuple[VLMConfig, AiConnectionConfig]
"""A question and whom to ask it."""


class VlmValidator:
    """Asks about each sign in an event until one is confirmed. Questions about
    the same classes stand in for each other: the next is asked when one gets no
    answer."""

    def __init__(self, questions: tuple[Asked, ...], media: EventMedia):
        self.questions = questions
        self.media = media

    def _about(self, event: DetectionEvent) -> list[list[Asked]]:
        """Those for the classes in it, and those that name none for a class that
        has none of its own or an event without classes. Each list is about the
        same classes."""
        found = {name for seen in event.observations for name in seen.confidence}
        own = {name for question, _ in self.questions for name in question.classes}
        signs: dict[frozenset[str], list[Asked]] = {}
        for one in self.questions:
            classes = frozenset(one[0].classes)
            if classes & found or (not classes and (not found or found - own)):
                signs.setdefault(classes, []).append(one)
        return list(signs.values())

    def validate(self, event: DetectionEvent) -> ValidationResult:
        signs = self._about(event)
        if not signs:
            return ValidationResult(ValidationStatus.UNVALIDATED)
        return ValidationResult(
            ValidationStatus.APPROVED
            if any(self._shows(event, questions) for questions in signs)
            else ValidationStatus.REJECTED
        )

    def _shows(self, event: DetectionEvent, questions: list[Asked]) -> bool:
        """The first answer to one of these questions."""
        failures: list[Failure] = []
        for number, (question, connection) in enumerate(questions, start=1):
            try:
                media = self._media(event, question)
            except MediaError as error:
                failures.append(Failure.MEDIA)
                logger.warning("Verifier %d: %s: %s", number, Failure.MEDIA, error)
                continue
            for model in connection.model:
                for attempt in range(1, question.attempts + 1):
                    try:
                        return ask(
                            connection, model, question.prompt, media, question.timeout
                        )
                    except NoAnswer as error:
                        failures.append(error.failure)
                        logger.warning(
                            "Verifier %d got no answer from %s: %s, attempt %d/%d",
                            number,
                            model,
                            error,
                            attempt,
                            question.attempts,
                        )
                        if not error.failure.passes:
                            break
                        if attempt < question.attempts:
                            sleep(min(2 ** (attempt - 1), 4))
        raise VlmUnavailable(failures)

    def _media(self, event: DetectionEvent, question: VLMConfig) -> Media:
        padding = question.crop_padding
        if question.strategy == "VIDEO":
            return Media(
                MP4,
                self.media.video(
                    event, width=1280, crf=28, padding=padding, plot=False
                ),
            )
        crop = self.media.crop(event, padding, plot=False)
        return Media(JPEG, self.media.original(event) if crop is None else crop)


# What a person can do about it.
_GUIDANCE = {
    Failure.KEY: "Check the API key and authentication headers.",
    Failure.FORBIDDEN: "Check the project's permissions.",
    Failure.MISSING: "Check the model's name and the URL.",
    Failure.LIMIT: "Check your quota or try later.",
    Failure.REJECTED: "Check that the model supports pictures and structured answers.",
    Failure.BUSY: "Try again later.",
    Failure.LATE: "Check the service's address and availability.",
    Failure.UNREACHABLE: "Check the service's address and your connection.",
    Failure.ANSWER: "Choose a model that supports structured answers.",
    Failure.MEDIA: "Try again later.",
}


def run_check(path: Path) -> int:
    """Check a saved connection with a made-up picture, the way an event is
    checked: never with a camera's or a recording's."""
    try:
        connection = AiConnectionConfig.model_validate_json(
            path.read_text(encoding="utf-8")
        )
    except (OSError, ValidationError):
        print("Check the AI model, endpoint and connection settings.")
        return 2
    sample = np.zeros((64, 64, 3), dtype=np.uint8)
    sample[16:48, 16:48] = 255
    event = DetectionEvent(
        "connection-test", (Observation(datetime(2026, 1, 1), sample, {}),)
    )
    question = VLMConfig(
        prompt="Is there a white square? Return the detected boolean.",
        strategy="IMAGE",
        attempts=1,
        # All models together stay within the time that somebody waits.
        timeout=20 / len(connection.model),
    )
    try:
        VlmValidator(((question, connection),), EventMedia()).validate(event)
    except VlmUnavailable as error:
        first = error.failures[0]
        print(f"{first.capitalize()}. {_GUIDANCE[first]}")
        return 1
    print("AI connection check passed.")
    return 0
