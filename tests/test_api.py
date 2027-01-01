"""API tests with a fake agent: free, no internet."""
import threading
import time

import pytest
from fastapi.testclient import TestClient

import api


class FakeAgent:
    """Each run() plays the next script: a list of steps, an error, or an Event to wait for."""

    def __init__(self, *scripts):
        self.scripts, self.asked, self.decisions = list(scripts), [], []

    def ask(self, text):
        self.asked.append(text)

    def decide(self, approved):
        self.decisions.append(approved)

    def run(self):
        for item in self.scripts.pop(0):
            if isinstance(item, Exception):
                raise item
            if isinstance(item, threading.Event):
                item.wait(5)
            else:
                yield item


ANSWER = {"type": "answer", "text": "done"}
APPROVAL = {"type": "approval", "name": "save_job", "input": {"job_id": "J2"}}


@pytest.fixture
def client():
    api.chats.clear()
    return TestClient(api.app)


def start(client, monkeypatch, *scripts):
    agent = FakeAgent(*scripts)
    monkeypatch.setattr(api, "make_agent", lambda text: agent)
    return agent, f"/chats/{client.post('/chats').json()['chat_id']}"


def wait(client, url):
    for _ in range(200):
        chat = client.get(url).json()
        if chat["status"] != "working":
            return chat
        time.sleep(0.01)
    raise AssertionError("still working")


def test_message_and_answer(client, monkeypatch):
    agent, url = start(client, monkeypatch, [ANSWER])
    assert client.post(f"{url}/messages", json={"text": "hi"}).status_code == 202
    chat = wait(client, url)
    assert chat["status"] == "ready" and agent.asked == ["hi"]
    assert chat["steps"] == [{"type": "user", "text": "hi"}, ANSWER]


@pytest.mark.parametrize("approved", [True, False])
def test_approval(client, monkeypatch, approved):
    agent, url = start(client, monkeypatch, [APPROVAL], [ANSWER])
    client.post(f"{url}/messages", json={"text": "save"})
    chat = wait(client, url)
    assert chat["status"] == "waiting_approval" and chat["approval"] == APPROVAL
    assert client.post(f"{url}/messages", json={"text": "more"}).status_code == 409
    client.post(f"{url}/approval", json={"approved": approved})
    chat = wait(client, url)
    assert agent.decisions == [approved] and chat["approval"] is None and chat["status"] == "ready"


def test_second_message_is_refused_while_working(client, monkeypatch):
    gate = threading.Event()
    agent, url = start(client, monkeypatch, [gate, ANSWER])
    client.post(f"{url}/messages", json={"text": "one"})
    assert client.post(f"{url}/messages", json={"text": "two"}).status_code == 409
    gate.set()
    wait(client, url)
    assert agent.asked == ["one"]


def test_error_then_retry(client, monkeypatch):
    _, url = start(client, monkeypatch, [RuntimeError("secret detail")], [ANSWER])
    client.post(f"{url}/messages", json={"text": "hi"})
    chat = wait(client, url)
    assert chat["status"] == "failed" and "secret detail" not in str(chat)
    client.post(f"{url}/retry")
    assert wait(client, url)["status"] == "ready"


def test_bad_requests(client, monkeypatch):
    _, url = start(client, monkeypatch)
    assert client.get("/chats/nope").status_code == 404
    assert client.post(f"{url}/messages", json={"text": ""}).status_code == 422
    assert client.post(f"{url}/approval", json={"approved": True}).status_code == 409
    assert client.post("/chats", files={"resume": ("a.pdf", b"not a pdf")}).status_code == 400
    assert client.post("/chats", files={"resume": ("a.pdf", b"x" * (api.MAX_PDF_BYTES + 1))}).status_code == 413


def test_pdf_upload_reaches_the_agent(client, monkeypatch):
    seen = []
    monkeypatch.setattr(api, "make_agent", lambda text: seen.append(text) or FakeAgent())
    with open(api.SAMPLE_RESUME, "rb") as pdf:
        assert client.post("/chats", files={"resume": ("cv.pdf", pdf)}).status_code == 201
    assert "Python" in seen[0]


def test_daily_limit_is_explained(client, monkeypatch):
    _, url = start(client, monkeypatch, [api.DailyLimitError("limit finished")])
    client.post(f"{url}/messages", json={"text": "hi"})
    chat = wait(client, url)
    assert chat["status"] == "failed" and chat["error"] == "limit finished"
