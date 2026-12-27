"""Ask an AI model a yes-or-no question about a picture or a video.

Google's Gemini is asked in its own way, the only one in which it takes a video.
Every other service is asked as OpenAI is, which most understand, also those
that run on a computer of one's own.
"""

from __future__ import annotations

from base64 import b64encode
from enum import StrEnum
from typing import Annotated, Any, NamedTuple

import requests
from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError

from aidetector.configuration.services import AiConnectionConfig

# The services that a model's name can begin with, as in `openai/gpt-5-mini`, and
# where they are unless the connection says so.
SERVICES = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "mistral": "https://api.mistral.ai/v1",
    "groq": "https://api.groq.com/openai/v1",
    "xai": "https://api.x.ai/v1",
    "ollama": "http://localhost:11434/v1",
    "lm_studio": "http://localhost:1234/v1",
    "hosted_vllm": "http://localhost:8000/v1",
}
JPEG, MP4 = "image/jpeg", "video/mp4"


class Media(NamedTuple):
    """The picture or the video that is asked about."""

    type: str
    content: bytes


class Failure(StrEnum):
    """Why there is no answer. A service's own words are not passed on: they may
    repeat the key."""

    KEY = "the key was refused"
    FORBIDDEN = "the key may not use the model"
    MISSING = "the model or address was not found"
    LIMIT = "the usage limit was reached"
    REJECTED = "the request was rejected"
    BUSY = "the service was not available"
    LATE = "there was no answer in time"
    UNREACHABLE = "the service could not be reached"
    ANSWER = "the answer was not in the form asked for"
    MEDIA = "the picture or video could not be made"

    @property
    def passes(self) -> bool:
        """Whether asking again may help."""
        return self in (Failure.LIMIT, Failure.BUSY, Failure.LATE, Failure.UNREACHABLE)


class NoAnswer(Exception):
    def __init__(self, failure: Failure):
        super().__init__(failure)
        self.failure = failure


_STATUS = {
    401: Failure.KEY,
    402: Failure.LIMIT,
    403: Failure.FORBIDDEN,
    404: Failure.MISSING,
    408: Failure.LATE,
    429: Failure.LIMIT,
    504: Failure.LATE,
}


class _Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    detected: StrictBool


class _Request(NamedTuple):
    url: str
    authorization: dict[str, str]
    body: dict[str, Any]
    reply: type[_Generated | _Decision | _Completion]


def ask(
    connection: AiConnectionConfig,
    model: str,
    question: str,
    media: Media,
    timeout: float,
) -> bool:
    """What `model` answers; raises `NoAnswer` when that is nothing."""
    service, _, name = model.partition("/")
    if service not in SERVICES:
        # Part of the name that the model has at the connection's own address.
        name = model
    address = connection.url or SERVICES.get(service)
    if address is None:
        raise NoAnswer(Failure.MISSING)
    form = _gemini if service == "gemini" else _openai
    request = form(address.rstrip("/"), connection.key, name, question, media)
    try:
        response = requests.post(
            request.url,
            json=request.body,
            headers=request.authorization | connection.headers,
            timeout=timeout,
        )
    except requests.Timeout:
        raise NoAnswer(Failure.LATE) from None
    except requests.RequestException:
        raise NoAnswer(Failure.UNREACHABLE) from None
    if not response.ok:
        raise NoAnswer(_refused(response))
    try:
        return request.reply.model_validate_json(response.content).detected
    except ValidationError:
        raise NoAnswer(Failure.ANSWER) from None


def _refused(response: requests.Response) -> Failure:
    status = response.status_code
    # Gemini calls a wrong key a bad request.
    if status == 400 and b"API_KEY_INVALID" in response.content:
        return Failure.KEY
    return _STATUS.get(status, Failure.BUSY if status >= 500 else Failure.REJECTED)


# Gemini


class _Part(BaseModel):
    text: str = ""
    thought: bool = False


class _Content(BaseModel):
    parts: list[_Part]


class _Candidate(BaseModel):
    content: _Content


class _Generated(BaseModel):
    candidates: Annotated[list[_Candidate], Field(min_length=1)]

    @property
    def detected(self) -> bool:
        parts = self.candidates[0].content.parts
        text = "".join(part.text for part in parts if not part.thought)
        return _Answer.model_validate_json(text).detected


class _Probability(BaseModel):
    noul: Annotated[float, Field(ge=0, le=1)]


class _Decisions(BaseModel):
    detected: _Probability


class _Decision(BaseModel):
    answers: _Decisions

    @property
    def detected(self) -> bool:
        return self.answers.detected.noul >= 0.5


def _gemini(
    address: str, key: str | None, model: str, question: str, media: Media
) -> _Request:
    data = b64encode(media.content).decode("ascii")
    authorization = {"x-goog-api-key": key} if key else {}
    if model.startswith("gemini-decision"):
        # These write no text: they give the probability of a yes.
        shown = "video" if media.type == MP4 else "image"
        return _Request(
            f"{address}/decisions",
            authorization,
            {
                "model": model,
                "input": [{"type": shown, "data": data, "mime_type": media.type}],
                "questions": {"detected": {"type": "noul", "instructions": question}},
            },
            _Decision,
        )
    return _Request(
        f"{address}/models/{model}:generateContent",
        authorization,
        {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": question},
                        {"inlineData": {"mimeType": media.type, "data": data}},
                    ],
                }
            ],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseJsonSchema": _Answer.model_json_schema(),
            },
        },
        _Generated,
    )


# OpenAI, and all that speak as it does


class _Message(BaseModel):
    content: str


class _Choice(BaseModel):
    message: _Message


class _Completion(BaseModel):
    choices: Annotated[list[_Choice], Field(min_length=1)]

    @property
    def detected(self) -> bool:
        return _Answer.model_validate_json(self.choices[0].message.content).detected


def _openai(
    address: str, key: str | None, model: str, question: str, media: Media
) -> _Request:
    data = b64encode(media.content).decode("ascii")
    shown = "video_url" if media.type == MP4 else "image_url"
    return _Request(
        f"{address}/chat/completions",
        {"Authorization": f"Bearer {key}"} if key else {},
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {
                            "type": shown,
                            shown: {"url": f"data:{media.type};base64,{data}"},
                        },
                    ],
                }
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "strict": True,
                    "schema": _Answer.model_json_schema(),
                },
            },
        },
        _Completion,
    )
