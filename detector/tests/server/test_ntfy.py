import httpx
import pytest

from aidetector.server.ntfy import new_topic, publish, subscribe_link
from aidetector.server.problems import Problem


def test_nobody_can_guess_a_topic_and_its_link_opens_the_ntfy_app_on_it():
    topic = new_topic()
    assert len(topic) > 30 and topic != new_topic()
    assert subscribe_link(topic) == f"ntfy://ntfy.sh/{topic}?display=AI%20Detector"


@pytest.mark.anyio
async def test_an_alarm_rings_and_a_notice_only_arrives(outside):
    await publish(outside.client(), "farm", "Koe kalft – nu", kind="alarm")
    await publish(outside.client(), "farm", "The camera is back")
    alarm, notice = outside.to("ntfy.sh")
    assert alarm.content.decode() == "Koe kalft – nu"
    assert alarm.headers["priority"] == "urgent"
    assert notice.headers["priority"] == "default"


@pytest.mark.anyio
async def test_it_is_told_why_nothing_was_sent(outside):
    outside.replies["ntfy.sh"] = lambda request: httpx.Response(429)
    with pytest.raises(Problem, match="ntfy_refused"):
        await publish(outside.client(), "farm", "Hello")

    def without_internet(request):
        raise httpx.ConnectError("no route")

    outside.replies["ntfy.sh"] = without_internet
    with pytest.raises(Problem, match="ntfy_unreachable"):
        await publish(outside.client(), "farm", "Hello")
