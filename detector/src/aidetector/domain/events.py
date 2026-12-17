from dataclasses import dataclass
from datetime import datetime

from aidetector.domain.models import CompressImage, DetectionEvent, Observation
from aidetector.domain.policy import EventPolicy

_WindowKey = tuple[str, tuple[int, float, float] | None]


@dataclass
class _Window:
    observations: list[Observation]
    first_match: datetime
    last_match: datetime
    matches: int
    min_frames: int
    max_duration: float
    inactivity_timeout: float
    best_index: int = 0


class EventAssembler:
    """Own event windows; callers supply source time and serialize access.

    When `policy` defines scalar thresholds, keeps one window per source (classic mode).
    When `policy` defines per-class thresholds (e.g. slow `tail_up` vs fast active calving),
    groups classes sharing identical `(min_frames, max_duration, inactivity_timeout)` into
    independent windows per source so fast classes never wait for slow classes.
    """

    def __init__(
        self,
        policy: EventPolicy,
        *,
        compress_image: CompressImage | None = None,
    ):
        self.policy = policy
        self._compress_image = compress_image
        self._windows: dict[_WindowKey, _Window] = {}

    def observe(
        self, source: str, observations: tuple[Observation, ...]
    ) -> list[DetectionEvent]:
        if not self.policy.per_class:
            return self._observe_single(source, observations)
        return self._observe_grouped(source, observations)

    def _observe_single(
        self, source: str, observations: tuple[Observation, ...]
    ) -> list[DetectionEvent]:
        key: _WindowKey = (source, None)
        rule = (
            int(self.policy.min_frames),
            float(self.policy.max_duration),
            float(self.policy.inactivity_timeout),
        )
        events: list[DetectionEvent] = []
        context: list[Observation] = []
        for observation in observations:
            events.extend(self._expire(key, observation.date))
            window = self._windows.get(key)
            if window is None:
                context.append(observation)
                if observation.confidence:
                    self._open(key, context, rule)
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

    def _observe_grouped(
        self, source: str, observations: tuple[Observation, ...]
    ) -> list[DetectionEvent]:
        events: list[DetectionEvent] = []
        context: list[Observation] = []
        for observation in observations:
            # Expire any active windows for this source first.
            for key in tuple(k for k in self._windows if k[0] == source):
                events.extend(self._expire(key, observation.date))

            # Partition this observation's detected classes by their (min_frames, max_duration, timeout) rule.
            by_rule: dict[tuple[int, float, float], dict[str, float]] = {}
            for name, score in observation.confidence.items():
                rule = self.policy.class_rule(name)
                by_rule.setdefault(rule, {})[name] = score

            if not by_rule:
                context.append(observation)
                # Append trailing frames to open windows for this source.
                for key in tuple(k for k in self._windows if k[0] == source):
                    window = self._windows[key]
                    if observation.date <= window.observations[-1].date:
                        continue
                    if (
                        observation.date - window.last_match
                    ).total_seconds() <= self.policy.trailing_time:
                        self._append(window, observation)
                continue

            for rule, conf_map in by_rule.items():
                key: _WindowKey = (source, rule)
                filtered_boxes = tuple(
                    b for b in observation.boxes if b.label in conf_map
                )
                scoped_obs = Observation(
                    observation.date,
                    observation.image,
                    conf_map,
                    boxes=filtered_boxes,
                    encoded_image=observation.encoded_image,
                )
                window = self._windows.get(key)
                if window is None:
                    self._open(key, [*context, scoped_obs], rule)
                else:
                    if scoped_obs.date <= window.observations[-1].date:
                        continue
                    window.last_match = scoped_obs.date
                    window.matches += 1
                    self._append(window, scoped_obs)

            # Open windows for OTHER rules not present in this frame may still want a trailing frame.
            for key in tuple(k for k in self._windows if k[0] == source):
                if key[1] in by_rule:
                    continue
                window = self._windows[key]
                if observation.date <= window.observations[-1].date:
                    continue
                if (
                    observation.date - window.last_match
                ).total_seconds() <= self.policy.trailing_time:
                    self._append(
                        window,
                        Observation(
                            observation.date,
                            observation.image,
                            {},
                            boxes=(),
                            encoded_image=observation.encoded_image,
                        ),
                    )
            context = []
        return events

    def advance(self, now: datetime) -> list[DetectionEvent]:
        events: list[DetectionEvent] = []
        for key in tuple(self._windows):
            events.extend(self._expire(key, now))
        return events

    def finish(self, source: str | None = None) -> list[DetectionEvent]:
        events: list[DetectionEvent] = []
        keys = (
            tuple(self._windows)
            if source is None
            else tuple(k for k in self._windows if k[0] == source)
        )
        for key in keys:
            if key in self._windows:
                events.extend(self._close(key))
        return events

    def _compress(self, observation: Observation) -> Observation:
        if self._compress_image is not None and observation.image is not None:
            return observation.with_encoded_image(
                self._compress_image(observation.image)
            )
        return observation

    def _open(
        self,
        key: _WindowKey,
        context: list[Observation],
        rule: tuple[int, float, float],
    ) -> None:
        matched = context[-1]
        best_index = max(range(len(context)), key=lambda i: context[i].score)
        observations = [
            observation if index == best_index else self._compress(observation)
            for index, observation in enumerate(context)
        ]
        min_frames, max_duration, inactivity_timeout = rule
        self._windows[key] = _Window(
            observations,
            matched.date,
            matched.date,
            1,
            min_frames=min_frames,
            max_duration=max_duration,
            inactivity_timeout=inactivity_timeout,
            best_index=best_index,
        )

    def _append(self, window: _Window, observation: Observation) -> None:
        best = window.observations[window.best_index]
        if observation.score > best.score:
            window.observations[window.best_index] = self._compress(best)
            window.best_index = len(window.observations)
            window.observations.append(observation)
            return
        window.observations.append(self._compress(observation))

    def _expire(self, key: _WindowKey, now: datetime) -> list[DetectionEvent]:
        window = self._windows.get(key)
        if window is None:
            return []
        duration = (now - window.first_match).total_seconds()
        inactivity = (now - window.last_match).total_seconds()
        if duration >= window.max_duration or (
            window.inactivity_timeout > 0
            and inactivity >= window.inactivity_timeout
        ):
            return self._close(key)
        return []

    def _close(self, key: _WindowKey) -> list[DetectionEvent]:
        window = self._windows.pop(key)
        if window.matches >= window.min_frames:
            return [DetectionEvent(key[0], tuple(window.observations))]
        return []
