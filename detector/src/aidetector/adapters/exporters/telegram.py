import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, time

from aidetector.adapters.http import Files, send_request
from aidetector.adapters.media import MediaError
from aidetector.adapters.media.event_media import EventMedia
from aidetector.application.ports import DeliveryError
from aidetector.configuration.detectors import TelegramConfig
from aidetector.configuration.services import QuietHours, RecipientConfig
from aidetector.contract.messages import Words
from aidetector.domain.models import EventResult, Individual

# Telegram refuses a message whose caption is longer.
CAPTION_MAX = 1024


@dataclass
class Wording:
    """What messages say, which the application can change at any time."""

    words: Words = field(default_factory=Words)
    facts: Callable[[str, str], Mapping[str, str]] = lambda kind, name: {}
    """What other systems tell of the individual of a kind with a name, by ID."""

    def called(self, individual: Individual) -> str:
        """Its name, or the names it resembles as a question."""
        names = " / ".join(individual.names) + ("" if individual.recognised else "?")
        full = self.words.individuals.get(individual.kind, "{name}")
        return full.replace("{name}", names)

    def told(self, kind: str, name: str, facts: tuple[str, ...]) -> list[str]:
        """Those of these facts that are known of the individual with this name."""
        known = self.facts(kind, name)
        return [known[fact] for fact in facts if fact in known]

    def introduced(self, individual: Individual, facts: tuple[str, ...]) -> str:
        """Its name, with these facts when only one can be meant."""
        names = individual.names
        told = self.told(individual.kind, names[0], facts) if len(names) == 1 else []
        return " · ".join((self.called(individual), *told))

    def caption(self, result: EventResult, facts: tuple[str, ...]) -> str:
        validated = result.validation.validated
        status = " ✅" if validated is True else " ❌" if validated is False else ""
        shown = [one for one in result.individuals if one.names]
        # Each that a doubtful one resembles, below the names and once.
        possible = dict.fromkeys(
            (one.kind, name)
            for one in shown
            if len(one.names) > 1
            for name in one.names
        )
        lines = [
            f"{result.event.best.score:.0%}{status}",
            f"{round(result.event.duration)} s",
            *(self.introduced(one, facts) for one in shown),
            *(
                " · ".join((name, *told))
                for kind, name in possible
                if (told := self.told(kind, name, facts))
            ),
        ]
        return "\n".join(lines)[:CAPTION_MAX]


def _review_buttons(result: EventResult) -> str:
    return json.dumps(
        {
            "inline_keyboard": [
                [
                    {
                        "text": "👍",
                        "callback_data": f"review:{result.id}:approved",
                    },
                    {
                        "text": "👎",
                        "callback_data": f"review:{result.id}:rejected",
                    },
                ]
            ]
        }
    )


def _is_quiet(hours: QuietHours | None, now: time) -> bool:
    if hours is None:
        return False
    start, end = time.fromisoformat(hours.start), time.fromisoformat(hours.end)
    if start <= end:
        return start <= now < end
    return now >= start or now < end


class TelegramExporter:
    def __init__(
        self,
        config: TelegramConfig,
        recipient: RecipientConfig,
        media: EventMedia,
        wording: Wording,
        facts: tuple[str, ...] = (),
        now: Callable[[], datetime] = datetime.now,
    ):
        self.config = config
        self.recipient = recipient
        self.media = media
        self.wording = wording
        self.facts = facts
        self._now = now
        self._attempted_alerts = 0

    def export(self, result: EventResult) -> None:
        try:
            attachments = self.media.attachments(
                result.event,
                self.config,
                result.individuals,
                image_max=10_000_000,
                video_max=12_000_000,
            )
        except MediaError as error:
            raise DeliveryError(str(error)) from error
        self._attempted_alerts += 1
        silent = (
            _is_quiet(self.recipient.quiet, self._now().time())
            or self._attempted_alerts % self.config.alert_every != 0
        )
        fields: dict[str, object] = {
            "chat_id": self.recipient.chat,
            "disable_notification": "true" if silent else "false",
        }
        caption = self.wording.caption(result, self.facts)
        files = {}
        if not attachments:
            method = "sendMessage"
            fields["text"] = caption
        elif len(attachments) == 1:
            attachment = attachments[0]
            kind = "video" if attachment.content_type == "video/mp4" else "photo"
            method = "sendVideo" if kind == "video" else "sendPhoto"
            fields["caption"] = caption
            files[kind] = (
                attachment.filename,
                attachment.content,
                attachment.content_type,
            )
        else:
            method = "sendMediaGroup"
            media: list[dict[str, str]] = [
                {
                    "type": "video" if item.content_type == "video/mp4" else "photo",
                    "media": f"attach://{item.name}",
                }
                for item in attachments
            ]
            media[0]["caption"] = caption
            fields["media"] = json.dumps(media)
            files = {
                item.name: (item.filename, item.content, item.content_type)
                for item in attachments
            }
        if method != "sendMediaGroup":
            fields["reply_markup"] = _review_buttons(result)
        sent = self._send(method, fields, files)
        if method == "sendMediaGroup":
            # Telegram albums cannot carry buttons; reply to the album instead.
            try:
                message_id = sent[0]["message_id"]
            except (KeyError, IndexError, TypeError) as error:
                raise DeliveryError(
                    "Telegram returned an invalid album response"
                ) from error
            self._send(
                "sendMessage",
                {
                    "chat_id": self.recipient.chat,
                    "text": self.wording.words.question,
                    "disable_notification": "true",
                    "reply_parameters": json.dumps({"message_id": message_id}),
                    "reply_markup": _review_buttons(result),
                },
                {},
            )

    def _send(self, method: str, fields: dict[str, object], files: Files):
        response = send_request(
            "POST",
            f"https://api.telegram.org/bot{self.recipient.token}/{method}",
            timeout=self.config.timeout,
            data=fields,
            files=files,
        )
        try:
            body = response.json()
            accepted = body["ok"]
        except (ValueError, KeyError, TypeError) as error:
            raise DeliveryError("Telegram returned an invalid response") from error
        if accepted is not True:
            raise DeliveryError("Telegram did not accept the message")
        return body.get("result")
