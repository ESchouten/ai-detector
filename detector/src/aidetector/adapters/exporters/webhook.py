import base64
import json
from typing import Any
from urllib.parse import urlencode

from aidetector.adapters.exporters.metadata import event_metadata
from aidetector.adapters.http import send_request
from aidetector.adapters.media import MediaError
from aidetector.adapters.media.event_media import Attachment, EventMedia
from aidetector.application.ports import DeliveryError
from aidetector.configuration.detectors import WebhookConfig
from aidetector.domain.models import EventResult


def phone_alarm(topic: str, detector: str) -> WebhookConfig:
    """Rings the phones that listen to this ntfy topic, at the highest priority,
    which a phone may let through Do Not Disturb, with a picture of the event.
    The detector's name goes in the address, where ntfy reads any language."""
    return WebhookConfig(
        url=f"https://ntfy.sh/{topic}?{urlencode({'message': detector})}",
        headers={
            "Title": "AI Detector",
            "Priority": "urgent",
            "Tags": "rotating_light",
            "Filename": "detection.jpg",
        },
        data_type="file",
        include_plot=True,
        include_crop=False,
        # The recording comes after this, and a detector that stops has 30 seconds
        # for both.
        timeout=15,
    )


class WebhookExporter:
    def __init__(self, config: WebhookConfig, media: EventMedia):
        self.config = config
        self.media = media

    def export(self, result: EventResult) -> None:
        headers = dict(self.config.headers or {})
        if self.config.token is not None:
            headers["Authorization"] = self.config.token
        content = self._content(result)
        headers.update(content.pop("headers", {}))
        send_request(
            self.config.method,
            self.config.url,
            timeout=self.config.timeout,
            headers=headers,
            **content,
        )

    def _content(self, result: EventResult) -> dict[str, Any]:
        if self.config.data_type == "file":
            try:
                attachments = self._attachments(result)
            except DeliveryError:
                # Without its picture, the text still has to arrive.
                attachments = []
            if not attachments:
                return {"data": self.config.body}
            [first, *_] = attachments
            return {
                "data": first.content,
                "headers": {"Content-Type": first.content_type},
            }
        if self.config.body is not None or self.config.data_type == "none":
            return {"data": self.config.body}
        payload = event_metadata(result, result.event.best.date.isoformat()).model_dump(
            mode="json",
            # The picture of that part goes by the same name.
            exclude={"crop"},
        )
        attachments = self._attachments(result)
        if self.config.data_type == "base64":
            payload.update(
                (item.name, base64.b64encode(item.content).decode("ascii"))
                for item in attachments
            )
            return {"json_body": payload}
        return {
            # A form holds only text, so what has parts goes as JSON.
            "data": {
                key: json.dumps(value) if isinstance(value, dict | list) else value
                for key, value in payload.items()
            },
            "files": {
                item.name: (item.filename, item.content, item.content_type)
                for item in attachments
            },
        }

    def _attachments(self, result: EventResult) -> list[Attachment]:
        try:
            return self.media.attachments(
                result.event,
                self.config,
                result.individuals,
                image_max=self.config.data_max,
                video_max=self.config.data_max,
            )
        except MediaError as error:
            raise DeliveryError(str(error)) from error
