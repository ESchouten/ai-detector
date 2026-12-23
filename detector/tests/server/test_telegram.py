"""Connecting a Telegram chat, and the thumbs under alerts that review recordings."""

import asyncio
import json
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from aidetector.server.problems import Problem
from aidetector.server.recordings import Address, Archive
from aidetector.server.telegram import PAIRING_FOR, Telegram, TelegramApi

TOKEN = "fixture-token"
EVENT = "a" * 32
ADDRESS = Address(
    category="activity", folder="unvalidated", timestamp="2026-09-30T10-00-00.000000"
)
METADATA = {
    "timestamp": ADDRESS.timestamp,
    "validated": None,
    "confidence": 0.9,
    "confidences": {"cow": 0.9},
    "detections": 1,
    "start": "2026-09-30T10:00:00",
    "end": "2026-09-30T10:00:02",
    "duration": 2,
    "event_id": EVENT,
}


class BotApi:
    """The Bot API in place of the network: each method answers from `replies`."""

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []
        self.replies = {
            "getMe": lambda body: {
                "is_bot": True,
                "first_name": "Farm alerts",
                "username": "FarmAlertsBot",
            },
            "getWebhookInfo": lambda body: {"url": ""},
            "getUpdates": lambda body: [],
            "sendMessage": lambda body: {"message_id": 50},
            "answerCallbackQuery": lambda body: True,
            "editMessageReplyMarkup": lambda body: True,
        }

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.telegram.org"
        method = request.url.path.rsplit("/", 1)[-1]
        body = json.loads(request.content)
        self.calls.append((method, body))
        reply = self.replies[method](body)
        if asyncio.iscoroutine(reply):
            reply = await reply
        return (
            reply
            if isinstance(reply, httpx.Response)
            else httpx.Response(200, json={"ok": True, "result": reply})
        )

    def methods(self):
        return [method for method, _ in self.calls]

    def sent(self, method):
        return [body for called, body in self.calls if called == method]


def refused(code, description="Refused"):
    return lambda body: httpx.Response(
        200, json={"ok": False, "error_code": code, "description": description}
    )


def start(update, code, chat=123):
    """The message a pairing link sends when it is opened."""
    return {
        "update_id": update,
        "message": {
            "text": f"/start {code}",
            "from": {"id": chat, "is_bot": False},
            "chat": {
                "id": chat,
                "type": "private",
                "first_name": "Farmer",
                "last_name": "One",
            },
        },
    }


def confirmation(update, code, user=123, chat=123, message=50):
    """The press on the button under a pairing's test message."""
    return {
        "update_id": update,
        "callback_query": {
            "id": f"callback-{update}",
            "data": code,
            "from": {"id": user, "is_bot": False},
            "message": {
                "message_id": message,
                "chat": {"id": chat, "type": "private" if chat > 0 else "channel"},
            },
        },
    }


def thumbs(chosen=None):
    return {
        "inline_keyboard": [
            [
                {
                    "text": "👍",
                    "callback_data": f"review:{EVENT}:approved",
                    **({"style": "success"} if chosen == "approved" else {}),
                },
                {
                    "text": "👎",
                    "callback_data": f"review:{EVENT}:rejected",
                    **({"style": "danger"} if chosen == "rejected" else {}),
                },
            ]
        ]
    }


def thumb(update=10, stage="approved", chat=123, shown=None, data=None):
    return {
        "update_id": update,
        "callback_query": {
            "id": f"callback-{update}",
            "data": data or f"review:{EVENT}:{stage}",
            "from": {"id": 123, "is_bot": False},
            "message": {
                "message_id": 42,
                "chat": {"id": chat, "type": "private" if chat > 0 else "channel"},
                "reply_markup": thumbs(shown),
            },
        },
    }


class Clock:
    def __init__(self):
        self.now = 1_800_000_000.0

    def __call__(self):
        return self.now


@pytest.fixture
def bot():
    return BotApi()


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def archive(tmp_path):
    folder = (
        tmp_path / "detections" / ADDRESS.category / ADDRESS.folder / ADDRESS.timestamp
    )
    folder.mkdir(parents=True)
    (folder / "metadata.json").write_text(json.dumps(METADATA))
    return Archive(tmp_path / "detections")


RECIPIENTS = [{"token": TOKEN, "chat": "123"}, {"token": TOKEN, "chat": "-456"}]


@pytest.fixture
def telegram(bot, archive, clock):
    api = TelegramApi(httpx.AsyncClient(transport=httpx.MockTransport(bot)))
    return Telegram(api, archive, lambda: RECIPIENTS, lambda: "en", clock)


def code_of(pairing):
    return parse_qs(urlsplit(pairing.url).query)["start"][0]


@pytest.mark.anyio
async def test_a_link_names_the_bot_and_holds_a_secret_apart_from_the_session(
    telegram, bot
):
    pairing = await telegram.begin(TOKEN, "private")
    assert pairing.bot.model_dump() == {
        "name": "Farm alerts",
        "username": "FarmAlertsBot",
    }
    assert pairing.url.startswith("https://t.me/FarmAlertsBot?start=")
    code = code_of(pairing)
    assert len(code) == 32 and len(pairing.id) == 43 and code != pairing.id
    assert TOKEN not in pairing.model_dump_json()
    assert pairing.expires == 1_800_000_000 + PAIRING_FOR
    assert bot.methods() == ["getMe", "getWebhookInfo"]
    telegram.cancel(code)
    assert (await telegram.poll(pairing.id)).state == "waiting"


@pytest.mark.anyio
@pytest.mark.parametrize("code", [401, 404])
async def test_a_wrong_token_is_told_and_frees_the_bot_for_another_try(
    telegram, bot, code
):
    valid = bot.replies["getMe"]
    bot.replies["getMe"] = refused(code, "Unauthorized")
    with pytest.raises(Problem, match="telegram_token_invalid"):
        await telegram.begin(TOKEN, "private")
    assert bot.methods() == ["getMe"]
    bot.replies["getMe"] = valid
    await telegram.begin(TOKEN, "private")


@pytest.mark.anyio
async def test_a_bot_with_a_webhook_is_refused_and_left_as_it_is(telegram, bot):
    bot.replies["getWebhookInfo"] = lambda body: {"url": "https://another.example/hook"}
    with pytest.raises(Problem, match="telegram_webhook"):
        await telegram.begin(TOKEN, "private")
    assert bot.methods() == ["getMe", "getWebhookInfo"]


@pytest.mark.anyio
async def test_only_the_exact_start_message_of_a_person_in_private_connects(
    telegram, bot
):
    pairing = await telegram.begin(TOKEN, "private")
    code = code_of(pairing)
    group = start(1, code)
    group["message"]["chat"]["type"] = "group"
    by_bot = start(4, code)
    by_bot["message"]["from"]["is_bot"] = True
    other_sender = start(5, code)
    other_sender["message"]["from"]["id"] = 999
    mention = start(6, code)
    mention["message"]["text"] = f"/start@FarmAlertsBot {code}"
    bot.replies["getUpdates"] = lambda body: [
        group,
        start(2, "unrelated-code"),
        start(3, f"{code} extra"),
        by_bot,
        other_sender,
        mention,
        confirmation(7, code),
    ]
    assert (await telegram.poll(pairing.id)).state == "waiting"
    bot.replies["getUpdates"] = lambda body: [start(8, code)]
    confirming = await telegram.poll(pairing.id)
    assert confirming.model_dump() == {
        "state": "confirming",
        "chat": {"id": "123", "name": "Farmer One"},
    }
    offsets = [body.get("offset") for body in bot.sent("getUpdates")]
    assert offsets == [None, 8]
    assert bot.sent("getUpdates")[0] == {
        "timeout": 3,
        "limit": 100,
        "allowed_updates": ["message", "callback_query"],
    }
    with pytest.raises(Problem, match="telegram_busy"):
        await telegram.begin(TOKEN, "private")
    bot.replies["getUpdates"] = lambda body: [confirmation(9, code)]
    assert (await telegram.poll(pairing.id)).state == "matched"
    asked = len(bot.calls)
    assert (await telegram.poll(pairing.id)).state == "matched"
    assert len(bot.calls) == asked, "a connected chat reads nothing more"


@pytest.mark.anyio
async def test_an_old_link_does_not_connect_a_new_pairing_of_the_same_bot(
    telegram, bot
):
    old = await telegram.begin(TOKEN, "private")
    bot.replies["getUpdates"] = lambda body: [start(1, code_of(old))]
    await telegram.poll(old.id)
    bot.replies["getUpdates"] = lambda body: [confirmation(2, code_of(old))]
    assert (await telegram.poll(old.id)).state == "matched"
    current = await telegram.begin(TOKEN, "private")
    assert code_of(current) != code_of(old)
    bot.replies["getUpdates"] = lambda body: [
        start(3, code_of(old)),
        start(4, code_of(current), 456),
    ]
    assert (await telegram.poll(current.id)).chat.id == "456"
    assert (await telegram.poll(old.id)).chat.id == "123"


@pytest.mark.anyio
async def test_an_expired_link_connects_nothing_also_when_it_expires_while_telegram_answers(
    telegram, bot, clock
):
    old = await telegram.begin(TOKEN, "private")
    clock.now += PAIRING_FOR
    with pytest.raises(Problem, match="telegram_pairing_expired"):
        await telegram.poll(old.id)
    assert "getUpdates" not in bot.methods()

    pairing = await telegram.begin(TOKEN, "private")

    def late(body):
        clock.now += PAIRING_FOR
        return [start(1, code_of(pairing))]

    bot.replies["getUpdates"] = late
    with pytest.raises(Problem, match="telegram_pairing_expired"):
        await telegram.poll(pairing.id)

    valid = bot.replies["getMe"]

    def slow(body):
        clock.now += PAIRING_FOR
        return valid(body)

    bot.replies["getMe"] = slow
    with pytest.raises(Problem, match="telegram_pairing_expired"):
        await telegram.begin(TOKEN, "private")
    bot.replies["getMe"] = valid
    await telegram.begin(TOKEN, "private")


@pytest.mark.anyio
async def test_a_bot_is_connected_once_at_a_time(telegram, bot):
    gate = asyncio.Event()
    valid = bot.replies["getMe"]

    async def waiting(body):
        await gate.wait()
        return valid(body)

    bot.replies["getMe"] = waiting
    beginning = asyncio.create_task(telegram.begin(TOKEN, "private"))
    await asyncio.sleep(0)
    with pytest.raises(Problem, match="telegram_busy"):
        await telegram.begin(TOKEN, "private")
    gate.set()
    await beginning
    assert bot.methods().count("getMe") == 1


@pytest.mark.anyio
async def test_another_program_reading_the_bot_is_told_and_the_bot_is_left_alone(
    telegram, bot
):
    pairing = await telegram.begin(TOKEN, "private")
    bot.replies["getUpdates"] = refused(409, "Conflict")
    with pytest.raises(Problem, match="telegram_in_use"):
        await telegram.poll(pairing.id)
    assert bot.methods() == ["getMe", "getWebhookInfo", "getUpdates"]


@pytest.mark.anyio
async def test_reviews_wait_while_a_chat_is_connected_and_read_the_same_messages(
    telegram, bot, archive
):
    pairing = await telegram.begin(TOKEN, "private")
    code = code_of(pairing)
    bot.replies["getUpdates"] = lambda body: [start(1, code), thumb(2)]
    assert (await telegram.poll(pairing.id)).state == "confirming"
    assert archive.review_of(ADDRESS).validated is True
    bot.replies["getUpdates"] = lambda body: [
        confirmation(3, code),
        thumb(4, "rejected"),
    ]
    assert (await telegram.poll(pairing.id)).state == "matched"
    assert archive.review_of(ADDRESS).validated is False
    bot.replies["getUpdates"] = lambda body: []
    await telegram.read_reviews()
    assert bot.sent("getUpdates")[-1]["offset"] == 5


@pytest.mark.anyio
async def test_unexpected_answers_of_telegram_ask_to_try_again_later(telegram, bot):
    valid = bot.replies["getMe"]
    bot.replies["getMe"] = lambda body: {
        "is_bot": True,
        "first_name": "Farm",
        "username": "../bad?token=secret",
    }
    with pytest.raises(Problem, match="telegram_unexpected"):
        await telegram.begin(TOKEN, "private")
    bot.replies["getMe"] = valid
    pairing = await telegram.begin(TOKEN, "private")
    for invalid in [None, {}, httpx.Response(503, text="<h1>Service unavailable</h1>")]:
        bot.replies["getUpdates"] = lambda body, invalid=invalid: invalid
        with pytest.raises(Problem, match="telegram_unexpected"):
            await telegram.poll(pairing.id)


@pytest.mark.anyio
@pytest.mark.parametrize("destination", ["group", "channel"])
async def test_choosing_a_group_or_channel_and_confirming_it_belong_to_who_opened_the_link(
    telegram, bot, destination
):
    pairing = await telegram.begin(TOKEN, destination)
    code = code_of(pairing)
    bot.replies["getUpdates"] = lambda body: [start(1, code)]
    assert (await telegram.poll(pairing.id)).state == "choosing"
    request = bot.sent("sendMessage")[0]["reply_markup"]["keyboard"][0][0][
        "request_chat"
    ]
    assert request["chat_is_channel"] == (destination == "channel")
    if destination == "channel":
        assert request["bot_administrator_rights"]["can_post_messages"] is True
    else:
        assert request["bot_is_member"] is True

    def shared(update, user, request_id=request["request_id"]):
        return {
            "update_id": update,
            "message": {
                "from": {"id": user, "is_bot": False},
                "chat": {"id": user, "type": "private"},
                "chat_shared": {
                    "request_id": request_id,
                    "chat_id": -456,
                    "title": "Barn team",
                },
            },
        }

    bot.replies["getUpdates"] = lambda body: [
        shared(2, 999),
        shared(3, 123, request["request_id"] + 1),
    ]
    assert (await telegram.poll(pairing.id)).state == "choosing"
    bot.replies["getUpdates"] = lambda body: [shared(4, 123)]
    confirming = await telegram.poll(pairing.id)
    assert confirming.model_dump() == {
        "state": "confirming",
        "chat": {"id": "-456", "name": "Barn team"},
    }
    assert bot.sent("sendMessage")[-1]["chat_id"] == "-456"
    bot.replies["getUpdates"] = lambda body: [
        confirmation(5, code, 999, -456),
        confirmation(6, code, 123, -789),
        confirmation(7, code, 123, -456, 51),
        confirmation(8, "old-code", 123, -456),
    ]
    assert (await telegram.poll(pairing.id)).state == "confirming"
    bot.replies["getUpdates"] = lambda body: [confirmation(9, code, 123, -456)]
    assert (await telegram.poll(pairing.id)).state == "matched"
    assert bot.methods()[-1] == "answerCallbackQuery"


@pytest.mark.anyio
async def test_a_test_message_that_cannot_be_delivered_connects_nothing(telegram, bot):
    pairing = await telegram.begin(TOKEN, "private")
    bot.replies["getUpdates"] = lambda body: [start(1, code_of(pairing))]
    bot.replies["sendMessage"] = refused(403, "Bot was blocked")
    with pytest.raises(Problem, match="telegram_refused"):
        await telegram.poll(pairing.id)
    with pytest.raises(Problem, match="telegram_busy"):
        await telegram.begin(TOKEN, "private")
    telegram.cancel(pairing.id)
    await telegram.begin(TOKEN, "private")


async def receive(telegram, bot, *updates, token=TOKEN):
    bot.replies["getUpdates"] = lambda body: list(updates)
    async with telegram.inbox.lock(token):
        await telegram.inbox.read(token)


@pytest.mark.anyio
async def test_thumbs_in_private_and_in_a_channel_of_the_same_bot_review_the_recording(
    telegram, bot, archive
):
    await receive(telegram, bot, thumb())
    assert archive.review_of(ADDRESS).validated is True
    assert (
        bot.sent("answerCallbackQuery")[-1]["text"]
        == "Confirmed. Saved in AI Detector."
    )
    await receive(telegram, bot, thumb(11, "rejected", -456))
    recording = archive.read(ADDRESS)
    assert (recording.stage, recording.validated, recording.review.source) == (
        "rejected",
        None,
        "telegram",
    )
    assert (
        bot.sent("answerCallbackQuery")[-1]["text"]
        == "Marked as a false alarm. Saved in AI Detector."
    )


@pytest.mark.anyio
async def test_the_pressed_thumb_stays_coloured_and_pressing_it_again_changes_nothing(
    telegram, bot
):
    await receive(
        telegram,
        bot,
        thumb(),
        thumb(11, "approved", 123, "approved"),
        thumb(12, "rejected", -456, "approved"),
    )
    assert bot.sent("editMessageReplyMarkup") == [
        {"chat_id": 123, "message_id": 42, "reply_markup": thumbs("approved")},
        {"chat_id": -456, "message_id": 42, "reply_markup": thumbs("rejected")},
    ]


@pytest.mark.anyio
async def test_a_review_is_saved_and_answered_when_its_alert_cannot_be_redrawn(
    telegram, bot, archive
):
    bot.replies["editMessageReplyMarkup"] = refused(
        400, "Bad Request: message not found"
    )
    await receive(telegram, bot, thumb())
    assert archive.review_of(ADDRESS).validated is True
    assert (
        bot.sent("answerCallbackQuery")[-1]["text"]
        == "Confirmed. Saved in AI Detector."
    )


@pytest.mark.anyio
async def test_unconnected_chats_another_bot_and_bots_do_not_review(
    telegram, bot, archive
):
    await receive(telegram, bot, thumb(10, "approved", 999))
    assert bot.calls[-1][1]["text"] == "This chat is not connected to AI Detector."
    await receive(telegram, bot, thumb(), token="different-token")
    by_bot = thumb()
    by_bot["callback_query"]["from"]["is_bot"] = True
    await receive(telegram, bot, by_bot)
    assert archive.review_of(ADDRESS) is None
    assert bot.sent("editMessageReplyMarkup") == []


@pytest.mark.anyio
async def test_a_missing_recording_or_another_button_never_claims_a_saved_review(
    telegram, bot, archive
):
    await receive(telegram, bot, thumb(data=f"review:{'b' * 32}:approved"))
    assert (
        bot.calls[-1][1]["text"]
        == "This recording is no longer available in AI Detector."
    )
    asked = len(bot.calls)
    await receive(telegram, bot, thumb(11, data="pairing-secret"))
    assert len(bot.calls) == asked + 1, "only the messages were read"
    assert archive.review_of(ADDRESS) is None


class ReadOnlyArchive(Archive):
    def review_event(self, event, validated, source):
        raise PermissionError("Read-only archive")


@pytest.mark.anyio
async def test_a_review_that_cannot_be_saved_is_told_and_read_again_later(
    bot, archive, clock
):
    api = TelegramApi(httpx.AsyncClient(transport=httpx.MockTransport(bot)))
    telegram = Telegram(
        api, ReadOnlyArchive(archive.directory), lambda: RECIPIENTS, lambda: "en", clock
    )
    bot.replies["getUpdates"] = lambda body: [thumb()]
    await telegram.read_reviews()
    assert bot.calls[-1][1]["text"] == "Could not save this review. Please try again."
    await telegram.read_reviews()
    assert len(bot.sent("getUpdates")) == 1, "tried again after half a minute"
    clock.now += 30
    await telegram.read_reviews()
    assert [body.get("offset") for body in bot.sent("getUpdates")] == [None, None]


@pytest.mark.anyio
async def test_a_test_message_says_what_it_is_and_a_refusal_reaches_the_caller(
    telegram, bot
):
    await telegram.test(TOKEN, "123")
    assert bot.sent("sendMessage")[-1]["text"].startswith("AI Detector setup test.")
    bot.replies["sendMessage"] = refused(400, "Bad Request: chat not found")
    with pytest.raises(Problem) as raised:
        await telegram.test(TOKEN, "123")
    assert raised.value.code == "telegram_refused"
    assert raised.value.params["description"] == "Bad Request: chat not found"


@pytest.mark.anyio
async def test_telegram_out_of_reach_is_told_without_the_token(archive):
    def unreachable(request):
        raise httpx.ConnectError(f"cannot reach {request.url}")

    api = TelegramApi(httpx.AsyncClient(transport=httpx.MockTransport(unreachable)))
    with pytest.raises(Problem) as raised:
        await api.send(TOKEN, "123", "Hello")
    assert raised.value.code == "telegram_unreachable"
    assert TOKEN not in repr(raised.value.params)
