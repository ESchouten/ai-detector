"""AI services that answer what a test tells them to."""

import json

import requests


def said(text):
    """An answer as OpenAI gives it."""
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


def generated(text):
    """And as Gemini does."""
    return {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}}]}


def decided(probability):
    """And as Gemini Decision does."""
    answer = {"type": "noul", "noul": probability}
    return {"answers": {"detected": answer}}


def replying(monkeypatch, *replies):
    """Have services reply in turn, the last from then on: each a reply, or an
    HTTP status or an exception. What is asked, by address."""
    asked = []
    waiting = list(replies)

    def post(url, **request):
        asked.append((url, request))
        reply = waiting.pop(0) if len(waiting) > 1 else waiting[0]
        if isinstance(reply, Exception):
            raise reply
        status, body = reply if isinstance(reply, tuple) else (200, reply)
        response = requests.Response()
        response.status_code = status
        response._content = json.dumps(body).encode()
        return response

    monkeypatch.setattr(requests, "post", post)
    return asked
