"""Connecting a Telegram chat, and the thumbs under alerts that review recordings."""

import json
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from aidetector.configuration.services import RecipientConfig
from aidetector.contract.review_buttons import review_buttons
from aidetector.server.problems import Problem
from aidetector.server.recordings import Archive, Filter
from aidetector.server.telegram.inbox import AGAIN, PAIRING_FOR, Telegram
from tests.server.test_recordings import record

TOKEN = "fixture-token"
EVENT = "a" * 32
PERSON, CHANNEL = 123, -456


class FakeTelegram:
    """The Bot API in place of the network. What comes in is kept until the
    bot's reader asks for what is after it, as Telegram does."""

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []
        self.refuses: dict[str, tuple[int, str]] = {}
        self.tells = {
            "getMe": {
                "id": 1,
                "is_bot": True,
                "first_name": "Farm alerts",
                "username": "FarmAlertsBot",
            },
            "getWebhookInfo": {"url": ""},
            "sendMessage": {"message_id": 50},
            "answerCallbackQuery": True,
            "editMessageReplyMarkup": True,
        }
        self.incoming: list[dict] = []
        self.meanwhile = lambda: None
        """What happens elsewhere while Telegram is asked for updates."""

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.telegram.org"
        method = request.url.path.rsplit("/", 1)[-1]
        fields = json.loads(request.content)
        self.calls.append((method, fields))
        if refused := self.refuses.get(method):
            code, description = refused
            reply = {"ok": False, "error_code": code, "description": description}
            return httpx.Response(code, json=reply)
        if method == "getUpdates":
            self.meanwhile()
            offset = fields.get("offset", 0)
            told = [each for each in self.incoming if each["update_id"] >= offset]
            return httpx.Response(200, json={"ok": True, "result": told})
        return httpx.Response(200, json={"ok": True, "result": self.tells[method]})

    def comes_in(self, **update):
        self.incoming.append({"update_id": len(self.incoming) + 1, **update})

    def message(self, text=None, person=PERSON, chat=None, bot=False, **more):
        chat = chat or {"id": person, "type": "private"}
        names = {"first_name": "Farmer", "last_name": "One"}
        message = {
            "message_id": 7,
            "from": {"id": person, "is_bot": bot},
            "chat": {**names, **chat},
            **({"text": text} if text else {}),
            **more,
        }
        self.comes_in(message=message)

    def press(
        self,
        data,
        person=PERSON,
        chat=PERSON,
        message=50,
        bot=False,
        username=None,
        **more,
    ):
        kind = "private" if chat > 0 else "channel"
        pressed = {
            "message_id": message,
            "chat": {"id": chat, "type": kind, "username": username},
            **more,
        }
        sender = {"id": person, "is_bot": bot}
        self.comes_in(
            callback_query={
                "id": f"press-{len(self.incoming)}",
                "from": sender,
                "data": data,
                "message": pressed,
            }
        )

    def thumb(self, stage="approved", event=EVENT, shown=None, **more):
        self.press(
            f"review:{event}:{stage}", reply_markup=review_buttons(event, shown), **more
        )

    def methods(self):
        return [method for method, _ in self.calls]

    def sent(self, method):
        return [fields for called, fields in self.calls if called == method]

    def said(self):
        """What the person who pressed last saw."""
        return self.sent("answerCallbackQuery")[-1]["text"]


class Clock:
    def __init__(self):
        self.now = 1_800_000_000.0

    def __call__(self):
        return self.now


@pytest.fixture
def fake():
    return FakeTelegram()


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def archive(tmp_path):
    record(tmp_path / "detections", event_id=EVENT)
    return Archive(tmp_path / "detections")


RECIPIENTS = [
    RecipientConfig(token=TOKEN, chat=str(PERSON)),
    RecipientConfig(token=TOKEN, chat=str(CHANNEL)),
]


def telegram_of(fake, archive, clock, recipients=RECIPIENTS):
    client = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    return Telegram(client, archive, lambda: recipients, lambda: "en", clock)


@pytest.fixture
def telegram(fake, archive, clock):
    return telegram_of(fake, archive, clock)


def recorded(archive):
    """The one recording there is."""
    return archive.page(Filter()).items[0]


def code_in(link):
    return parse_qs(urlsplit(link.url).query)["start"][0]


# ---- connecting a chat -------------------------------------------------------------------


@pytest.mark.anyio
async def test_a_link_opens_the_bot_and_who_sees_it_cannot_follow_the_pairing(
    telegram, fake
):
    link = await telegram.begin(TOKEN, "private")
    assert link.bot == "Farm alerts"
    assert link.url.startswith("https://t.me/FarmAlertsBot?start=")
    assert link.expires == 1_800_000_000 + PAIRING_FOR
    assert code_in(link) != link.id and TOKEN not in link.model_dump_json()
    with pytest.raises(Problem, match="telegram_pairing_gone"):
        await telegram.poll(code_in(link))


@pytest.mark.anyio
@pytest.mark.parametrize("code", [401, 404])
async def test_a_wrong_token_is_told(telegram, fake, code):
    fake.refuses["getMe"] = (code, "Unauthorized")
    with pytest.raises(Problem, match="telegram_token_invalid"):
        await telegram.begin(TOKEN, "private")


@pytest.mark.anyio
async def test_a_bot_that_another_program_listens_to_is_told_and_left_as_it_is(
    telegram, fake
):
    fake.tells["getWebhookInfo"] = {"url": "https://another.example/hook"}
    with pytest.raises(Problem, match="telegram_webhook"):
        await telegram.begin(TOKEN, "private")
    fake.tells["getWebhookInfo"] = {"url": ""}
    link = await telegram.begin(TOKEN, "private")
    fake.refuses["getUpdates"] = (409, "Conflict")
    with pytest.raises(Problem, match="telegram_in_use"):
        await telegram.poll(link.id)
    assert set(fake.methods()) == {"getMe", "getWebhookInfo", "getUpdates"}


@pytest.mark.anyio
async def test_a_person_connects_their_own_chat_by_opening_the_link_and_confirming(
    telegram, fake
):
    link = await telegram.begin(TOKEN, "private")
    code = code_in(link)
    fake.message(f"/start {code}", chat={"id": -5, "type": "group"})
    fake.message("/start another-code")
    fake.message(f"/start {code} and more")
    fake.message(f"/start {code}", bot=True)
    fake.press(code)
    assert (await telegram.poll(link.id)).model_dump() == {"step": "open", "chat": None}
    fake.message(f"/start {code}")
    chat = {"id": "123", "name": "Farmer One"}
    assert (await telegram.poll(link.id)).model_dump() == {
        "step": "confirm",
        "chat": chat,
    }
    question = fake.sent("sendMessage")[-1]
    assert question["chat_id"] == "123"
    [[button]] = question["reply_markup"]["inline_keyboard"]
    assert button["text"] == "Confirm connection"
    fake.press(button["callback_data"])
    assert (await telegram.poll(link.id)).model_dump() == {
        "step": "connected",
        "chat": chat,
    }
    asked = len(fake.calls)
    assert (await telegram.poll(link.id)).step == "connected"
    assert len(fake.calls) == asked, "nothing more has to come in"


@pytest.mark.anyio
async def test_a_chat_is_also_connected_by_what_comes_in_while_reviews_are_read(
    telegram, fake, archive
):
    link = await telegram.begin(TOKEN, "private")
    fake.message(f"/start {code_in(link)}")
    fake.thumb()
    await telegram.read_reviews()
    assert recorded(archive).stage == "approved"
    assert (await telegram.poll(link.id)).step == "confirm"
    fake.press(code_in(link))
    fake.thumb("rejected")
    assert (await telegram.poll(link.id)).step == "connected"
    assert recorded(archive).stage == "rejected"


@pytest.mark.anyio
async def test_each_link_connects_only_its_own_chat(telegram, fake):
    old = await telegram.begin(TOKEN, "private")
    new = await telegram.begin(TOKEN, "private")
    fake.message(f"/start {code_in(old)}")
    assert (await telegram.poll(new.id)).step == "open"
    fake.message(f"/start {code_in(new)}", person=789)
    assert (await telegram.poll(new.id)).chat.id == "789"
    assert (await telegram.poll(old.id)).chat.id == "123"
    telegram.cancel(old.id)
    with pytest.raises(Problem, match="telegram_pairing_gone"):
        await telegram.poll(old.id)


@pytest.mark.anyio
async def test_an_expired_link_connects_nothing_also_when_it_expires_meanwhile(
    telegram, fake, clock
):
    link = await telegram.begin(TOKEN, "private")
    fake.message(f"/start {code_in(link)}")

    def pass_by():
        clock.now += PAIRING_FOR

    fake.meanwhile = pass_by
    for _ in range(2):
        with pytest.raises(Problem, match="telegram_pairing_gone"):
            await telegram.poll(link.id)
    assert fake.methods().count("getUpdates") == 1
    assert fake.sent("sendMessage") == []


@pytest.mark.anyio
@pytest.mark.parametrize("destination", ["group", "channel"])
async def test_who_opened_the_link_picks_the_group_or_channel_and_confirms_it_there(
    telegram, fake, destination
):
    link = await telegram.begin(TOKEN, destination)
    code = code_in(link)
    fake.message(f"/start {code}")
    assert (await telegram.poll(link.id)).step == "choose"
    [[button]] = fake.sent("sendMessage")[0]["reply_markup"]["keyboard"]
    asked = button["request_chat"]
    assert asked["chat_is_channel"] == (destination == "channel")
    if destination == "channel":
        assert asked["bot_administrator_rights"]["can_post_messages"] is True
        assert asked["bot_administrator_rights"]["can_delete_messages"] is False
    else:
        assert asked["bot_is_member"] is True

    chosen = {"request_id": asked["request_id"], "chat_id": CHANNEL}
    fake.message(person=999, chat_shared=chosen)
    fake.message(chat_shared={**chosen, "request_id": asked["request_id"] + 1})
    assert (await telegram.poll(link.id)).step == "choose"
    fake.message(chat_shared={**chosen, "title": "Barn team"})
    assert (await telegram.poll(link.id)).model_dump() == {
        "step": "confirm",
        "chat": {"id": "-456", "name": "Barn team"},
    }
    assert fake.sent("sendMessage")[-1]["chat_id"] == "-456"

    fake.press(code, person=999, chat=CHANNEL)
    fake.press(code, chat=-789)
    fake.press(code, chat=CHANNEL, message=51)
    fake.press("old-code", chat=CHANNEL)
    assert (await telegram.poll(link.id)).step == "confirm"
    fake.press(code, chat=CHANNEL)
    assert (await telegram.poll(link.id)).step == "connected"


@pytest.mark.anyio
async def test_a_chat_is_not_connected_until_its_test_message_arrives(telegram, fake):
    link = await telegram.begin(TOKEN, "private")
    fake.message(f"/start {code_in(link)}")
    fake.refuses["sendMessage"] = (403, "Forbidden: bot was blocked by the user")
    with pytest.raises(Problem) as refused:
        await telegram.poll(link.id)
    assert refused.value.code == "telegram_refused"
    assert (
        refused.value.params["description"] == "Forbidden: bot was blocked by the user"
    )
    # The person lets the bot write to them.
    del fake.refuses["sendMessage"]
    assert (await telegram.poll(link.id)).step == "confirm"


@pytest.mark.anyio
async def test_what_a_newer_telegram_sends_is_passed_over(telegram, fake):
    link = await telegram.begin(TOKEN, "private")
    fake.comes_in(message={"something": "new"})
    fake.message(f"/start {code_in(link)}")
    assert (await telegram.poll(link.id)).step == "confirm"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(503, text="<h1>Service unavailable</h1>"),
        httpx.Response(200, json=None),
        httpx.Response(200, json={"ok": True, "result": {"username": "../bad"}}),
    ],
)
async def test_an_answer_that_is_not_telegrams_is_told_as_such(answer, archive, clock):
    telegram = telegram_of(lambda request: answer, archive, clock)
    with pytest.raises(Problem, match="telegram_unexpected"):
        await telegram.begin(TOKEN, "private")


@pytest.mark.anyio
async def test_telegram_out_of_reach_is_told_without_the_token(archive, clock):
    def away(request):
        raise httpx.ConnectError(f"cannot reach {request.url}")

    with pytest.raises(Problem, match="telegram_unreachable") as error:
        await telegram_of(away, archive, clock).test(TOKEN, "123")
    assert TOKEN not in repr(error.value) and error.value.__cause__ is None


@pytest.mark.anyio
async def test_a_test_message_says_what_it_is(telegram, fake):
    await telegram.test(TOKEN, "123")
    [message] = fake.sent("sendMessage")
    assert message["chat_id"] == "123"
    assert message["text"].startswith("AI Detector setup test.")


# ---- reviews -----------------------------------------------------------------------------


@pytest.mark.anyio
async def test_a_thumb_in_a_connected_chat_reviews_the_recording_and_stays_coloured(
    telegram, fake, archive
):
    fake.thumb("approved")
    await telegram.read_reviews()
    assert recorded(archive).stage == "approved"
    assert fake.said() == "Confirmed. Saved in AI Detector."
    fake.thumb("approved", shown=True)
    fake.thumb("rejected", shown=True, chat=CHANNEL)
    await telegram.read_reviews()
    recording = recorded(archive)
    assert recording.stage == "rejected" and recording.review.source == "telegram"
    assert fake.said() == "Marked as a false alarm. Saved in AI Detector."
    # Pressing the coloured one again changes nothing, which Telegram would refuse.
    assert fake.sent("editMessageReplyMarkup") == [
        {
            "chat_id": PERSON,
            "message_id": 50,
            "reply_markup": review_buttons(EVENT, True),
        },
        {
            "chat_id": CHANNEL,
            "message_id": 50,
            "reply_markup": review_buttons(EVENT, False),
        },
    ]


@pytest.mark.anyio
async def test_a_review_is_saved_also_when_the_alert_cannot_show_it(
    telegram, fake, archive
):
    fake.refuses["editMessageReplyMarkup"] = (400, "Bad Request: message not found")
    fake.refuses["answerCallbackQuery"] = (400, "Bad Request: query is too old")
    fake.thumb()
    await telegram.read_reviews()
    assert recorded(archive).stage == "approved"


@pytest.mark.anyio
async def test_only_people_in_a_connected_chat_review(fake, archive, clock):
    public = [RecipientConfig(token=TOKEN, chat="@BarnTeam")]
    telegram = telegram_of(fake, archive, clock, public)
    fake.thumb(chat=999)
    await telegram.read_reviews()
    assert fake.said() == "This chat is not connected to AI Detector."
    fake.thumb(chat=CHANNEL, username="barnteam", bot=True)
    await telegram.read_reviews()
    assert recorded(archive).review is None
    fake.thumb(chat=CHANNEL, username="barnteam")
    await telegram.read_reviews()
    assert recorded(archive).review.validated is True


@pytest.mark.anyio
async def test_a_removed_recording_is_told_and_another_button_is_not_answered(
    telegram, fake
):
    fake.thumb(event="b" * 32)
    fake.press("something-else")
    await telegram.read_reviews()
    [answer] = fake.sent("answerCallbackQuery")
    assert answer["text"] == "This recording is no longer available in AI Detector."


@pytest.mark.anyio
async def test_a_review_that_cannot_be_saved_is_told_and_read_again_later(
    fake, archive, clock
):
    class ReadOnly(Archive):
        def review_event(self, event, validated, by):
            raise PermissionError("Read-only disk")

    telegram = telegram_of(fake, ReadOnly(archive.directory), clock)
    fake.thumb()
    await telegram.read_reviews()
    assert fake.said() == "Could not save this review. Please try again."
    await telegram.read_reviews()
    assert fake.methods().count("getUpdates") == 1
    clock.now += AGAIN
    await telegram.read_reviews()
    assert [asked.get("offset") for asked in fake.sent("getUpdates")] == [None, None]
