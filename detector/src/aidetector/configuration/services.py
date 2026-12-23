"""What an installation is connected to: who is alerted, the phone alarm, the AI
models that are asked about an event, and the systems that know individuals."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, field_validator

from aidetector.configuration.common import (
    ClockTime,
    ConfigModel,
    HttpConfig,
    NonEmptyString,
    PositiveDuration,
    http_url,
    one_or_more,
)


class QuietHours(ConfigModel):
    """A daily period, in this computer's local time; it may run past midnight."""

    start: ClockTime
    end: ClockTime


class RecipientConfig(ConfigModel):
    """A person, group or channel on Telegram, and the bot that writes to it."""

    name: NonEmptyString | None = None
    token: NonEmptyString = Field(repr=False, description="The bot's token.")
    chat: NonEmptyString
    quiet: QuietHours | None = Field(
        default=None, description="Alerts in this period arrive without sound."
    )


class AlarmConfig(ConfigModel):
    """The alarm that a detector can ring on phones, through ntfy."""

    topic: Annotated[str, Field(pattern=r"^[-_A-Za-z0-9]{1,64}$", repr=False)] = Field(
        description="The ntfy topic the phones listen to. Whoever knows it can "
        "read and ring the alarm."
    )
    outages: bool = Field(
        default=False,
        description="Also tell the phones, without ringing them, when a camera "
        "is no longer watched.",
    )


class AiConnectionConfig(ConfigModel):
    """An AI model that can be asked about an event, and how to reach it."""

    name: NonEmptyString | None = None
    model: Annotated[tuple[NonEmptyString, ...], Field(min_length=1)] = Field(
        description="The service and the name of the model there, such as "
        '"gemini/gemini-3.8-flash", or several to try in this order.'
    )
    key: str | None = Field(
        default=None,
        repr=False,
        description="The provider's API key; none for a service that asks for none.",
    )
    url: str | None = Field(
        default=None,
        repr=False,
        description="Where the service answers, for one that the model's name does "
        "not begin with: any that takes chat completions as OpenAI does.",
    )
    headers: dict[str, str] = Field(default_factory=dict, repr=False)

    @field_validator(
        "model",
        mode="before",
        json_schema_input_type=NonEmptyString
        | Annotated[list[NonEmptyString], Field(min_length=1)],
    )
    @classmethod
    def normalize_models(cls, value: object) -> object:
        return one_or_more(value)


class AgrigateConfig(ConfigModel):
    """Agrigate, which reads who is at a place from a farm's own systems, such
    as its milking robots, and knows the cows of its herd."""

    url: NonEmptyString = Field(repr=False, description="Where it answers.")
    token: str | None = Field(
        default=None, repr=False, description="Its token, when it asks for one."
    )

    @field_validator("url")
    @classmethod
    def http_url(cls, value: str) -> str:
        return http_url(value, "Agrigate's URL is invalid")


Provider = Literal["agrigate"]


class ProvidersConfig(ConfigModel):
    """The other systems of this installation that know its individuals. The web
    application follows them and passes on to the detector what they say."""

    agrigate: AgrigateConfig | None = None


class HealthcheckConfig(HttpConfig):
    interval: PositiveDuration = 60
    timeout: PositiveDuration = 5
