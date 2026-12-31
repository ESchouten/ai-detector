from dataclasses import dataclass
from datetime import datetime

from aidetector.domain.models import CompressImage, DetectionEvent, Observation
from aidetector.domain.policy import EventPolicy

# Seconds back that no order of pictures explains.
CLOCK_SET_BACK = 60


@dataclass
class _Window:
    observations: list[Observation]
    first_match: datetime
    last_match: datetime
    matches: int
    best_index: int = 0


class EventAssembler:
    """Own event windows; callers supply source time and serialize access."""

    def __init__(
        self,
        policy: EventPolicy,
        *,
        compress_image: CompressImage | None = None,
    ):
        self.policy = policy
        self._compress_image = compress_image
        self._windows: dict[str, _Window] = {}
        # Per camera the last stretch of the policy's interval with a picture.
        self._stretches: dict[str, float] = {}

    def _spaced(
        self, camera: str, observations: tuple[Observation, ...]
    ) -> tuple[Observation, ...]:
        """Of these, what the policy's interval leaves: one picture per stretch
        of that long, however often there is one."""
        if not self.policy.interval or not observations:
            return observations
        latest = observations[-1]
        stretch = latest.date.timestamp() // self.policy.interval
        if self._stretches.get(camera) == stretch:
            return ()
        self._stretches[camera] = stretch
        return (latest,)

    def observe(
        self, camera: str, observations: tuple[Observation, ...]
    ) -> list[DetectionEvent]:
        events: list[DetectionEvent] = []
        context: list[Observation] = []
        for observation in self._spaced(camera, observations):
            # Expire first so an observation at the boundary starts the next window.
            events.extend(self._expire(camera, observation.date))
            window = self._windows.get(camera)
            if window is None:
                context.append(observation)
                if observation.confidence:
                    self._open(camera, context)
                    context = []
                continue
            if observation.date <= window.observations[-1].date:
                continue
            if observation.confidence:
                window.last_match = observation.date
                window.matches += 1
                self._append(window, observation)
            elif (
                observation.date - window.last_match
            ).total_seconds() <= self.policy.trailing_time:
                self._append(window, observation)
        return events

    def advance(self, now: datetime) -> list[DetectionEvent]:
        events: list[DetectionEvent] = []
        for camera in tuple(self._windows):
            events.extend(self._expire(camera, now))
        return events

    def finish(self, camera: str | None = None) -> list[DetectionEvent]:
        events: list[DetectionEvent] = []
        cameras = tuple(self._windows) if camera is None else (camera,)
        for name in cameras:
            if name in self._windows:
                events.extend(self._close(name))
        return events

    def _compress(self, observation: Observation) -> Observation:
        if self._compress_image is not None and observation.image is not None:
            return observation.with_encoded_image(
                self._compress_image(observation.image)
            )
        return observation

    def _open(self, camera: str, context: list[Observation]) -> None:
        matched = context[-1]
        best_index = max(range(len(context)), key=lambda i: context[i].score)
        observations = [
            observation if index == best_index else self._compress(observation)
            for index, observation in enumerate(context)
        ]
        self._windows[camera] = _Window(
            observations, matched.date, matched.date, 1, best_index=best_index
        )

    def _append(self, window: _Window, observation: Observation) -> None:
        best = window.observations[window.best_index]
        if observation.score > best.score:
            # Keep only the highest-scoring observation raw; compress the displaced best.
            window.observations[window.best_index] = self._compress(best)
            window.best_index = len(window.observations)
            window.observations.append(observation)
            return
        window.observations.append(self._compress(observation))

    def _expire(self, camera: str, now: datetime) -> list[DetectionEvent]:
        window = self._windows.get(camera)
        if window is None:
            return []
        duration = (now - window.first_match).total_seconds()
        inactivity = (now - window.last_match).total_seconds()
        if (
            duration >= self.policy.max_duration
            or (
                self.policy.inactivity_timeout > 0
                and inactivity >= self.policy.inactivity_timeout
            )
            # The clock was set back, as in autumn.
            or inactivity < -CLOCK_SET_BACK
        ):
            return self._close(camera)
        return []

    def _close(self, camera: str) -> list[DetectionEvent]:
        window = self._windows.pop(camera)
        if window.matches >= self.policy.min_frames:
            return [DetectionEvent(camera, tuple(window.observations))]
        return []
