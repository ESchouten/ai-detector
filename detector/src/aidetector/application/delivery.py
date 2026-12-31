import logging
from dataclasses import dataclass
from uuid import uuid4

from aidetector.application.pipeline import VerificationPipeline
from aidetector.application.ports import (
    DeliveryError,
    EventExporter,
    EventIdentifier,
    IdentificationUnavailable,
    ReportStatus,
    StatusEvent,
    ignore_status,
)
from aidetector.domain.models import (
    DetectionEvent,
    EventResult,
    Identification,
    ValidationResult,
    ValidationStatus,
)
from aidetector.domain.policy import Cooldown, ExportPolicy, Told

logger = logging.getLogger(__name__)
_NO_VERIFICATION = VerificationPipeline()


@dataclass(frozen=True)
class Destination:
    name: str
    exporter: EventExporter
    policy: ExportPolicy
    # What it was told of the individuals; None for one that gets everything.
    told: Told | None = None


@dataclass(frozen=True)
class DeliveryReport:
    result: EventResult | None
    failures: int = 0


class EventDelivery:
    """Validate, identify and deliver the events of a detector in order through
    domain policies."""

    def __init__(
        self,
        detector: str,
        destinations: tuple[Destination, ...],
        cooldown: Cooldown,
        verification: VerificationPipeline = _NO_VERIFICATION,
        report_status: ReportStatus = ignore_status,
        identifier: EventIdentifier | None = None,
        kind: str | None = None,
    ):
        self.detector = detector
        self.kind = kind
        self.destinations = destinations
        self.cooldown = cooldown
        self.verification = verification
        self.report_status = report_status
        self.identifier = identifier

    def deliver(self, event: DetectionEvent) -> DeliveryReport:
        logger.info(
            "Event collected: %d frame(s) over %.2fs; best confidence: %s",
            len(event.observations),
            event.duration,
            dict(event.best.confidence),
        )
        if not self.cooldown.allows(event):
            logger.info("Event skipped: not enough frames outside cooldown")
            return DeliveryReport(None)

        validation = self._validate(event)
        logger.info("Event validation: %s", validation.status.value)
        result = EventResult(
            event,
            validation,
            id=uuid4().hex,
            detector=self.detector,
            kind=self.kind,
            identification=self._identify(event, validation),
        )
        self.cooldown.record(result)
        failures = 0
        first_unexpected: Exception | None = None
        for destination in self.destinations:
            if not destination.policy.accepts(event, validation):
                logger.info(
                    "Export to %s skipped by confidence or validation policy",
                    destination.name,
                )
                continue
            told = destination.told
            if told is not None and told.knows(result):
                logger.info("Export to %s skipped: told before", destination.name)
                continue
            try:
                logger.info("Exporting event to %s", destination.name)
                destination.exporter.export(result)
                self.report_status(
                    StatusEvent("delivery", event.camera, destination=destination.name)
                )
                logger.info("Event delivered to %s", destination.name)
                if told is not None:
                    told.tell(result)
            except DeliveryError as error:
                failures += 1
                logger.error("Delivery to %s failed: %s", destination.name, error)
                self.report_status(
                    StatusEvent(
                        "delivery_failed",
                        event.camera,
                        destination=destination.name,
                    )
                )
            except Exception as error:
                # Try independent destinations before the supervisor stops this worker.
                logger.exception("Unexpected delivery failure at %s", destination.name)
                if first_unexpected is None:
                    first_unexpected = error
        if first_unexpected is not None:
            raise first_unexpected
        return DeliveryReport(result, failures)

    def _identify(
        self, event: DetectionEvent, validation: ValidationResult
    ) -> Identification | None:
        if self.identifier is None or validation.status is ValidationStatus.REJECTED:
            return None
        try:
            individuals = self.identifier.identify(event)
        except IdentificationUnavailable as error:
            logger.error("Recognising individuals failed: %s", error)
            return Identification(error=str(error))
        except Exception as error:
            # Names are extra: a fault in them must not stop the alerts.
            logger.exception("Recognising individuals failed unexpectedly")
            return Identification(error=f"Recognising individuals failed: {error}")
        logger.info(
            "Individuals: %s",
            ", ".join(
                individual.name
                or "/".join(candidate.name for candidate in individual.candidates)
                or "unnamed"
                for individual in individuals
            )
            or "none tracked",
        )
        return Identification(individuals)

    def _validate(self, event: DetectionEvent) -> ValidationResult:
        validation = self.verification.validate(event)
        if not self.verification.enabled:
            return validation
        failed = validation.status == ValidationStatus.FAILED
        if failed:
            logger.error("Event validation unavailable: %s", validation.error)
        self.report_status(
            StatusEvent("validation_failed" if failed else "validation", event.camera)
        )
        return validation
