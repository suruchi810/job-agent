"""Voice tests with a fake Whisper: free, no internet."""
from types import SimpleNamespace

import httpx
import pytest
from openai import APIConnectionError, BadRequestError, RateLimitError

import api
import voice
from tests.test_api import client, fresh, new_user  # noqa: F401 (pytest fixtures)

REQUEST = httpx.Request("POST", "https://example.com")


def send(client, data=b"sound", name="voice.m4a"):
    return client.post("/transcribe", files={"audio": (name, data)})


@pytest.fixture(autouse=True)
def no_real_calls(monkeypatch):
    monkeypatch.setattr(api, "read_secrets", lambda: {"GROQ_API_KEY": "fake"})
    monkeypatch.setattr(api, "transcribe", lambda data, name, key: "Python jobs")
    api.recordings.clear()


@pytest.mark.parametrize("heard, text", [
    (" Mere liye job dhoondo. ", "Mere liye job dhoondo."), (" Thank you.", ""), (" you", ""), ("", ""),
    ("Thank you, now save it", "Thank you, now save it"),
])
def test_whisper_text(heard, text):
    seen = {}
    create = lambda **options: seen.update(options) or SimpleNamespace(text=heard)
    fake = SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create)))
    assert voice.transcribe(b"sound", "voice.webm", "key", fake) == text
    assert seen["file"] == ("voice.webm", b"sound")


def test_transcribe(client):
    assert send(client).json() == {"text": "Python jobs"}


def test_needs_login(client):
    del client.headers["Authorization"]
    assert send(client).status_code == 401


def test_bad_files(client, monkeypatch):
    assert send(client, name="notes.txt").status_code == 400
    assert send(client, data=b"").status_code == 400
    monkeypatch.setattr(api, "MAX_AUDIO_BYTES", 3)
    assert send(client).status_code == 413


@pytest.mark.parametrize("error, status", [
    (RateLimitError("limit", response=httpx.Response(429, request=REQUEST), body=None), 503),
    (BadRequestError("bad", response=httpx.Response(400, request=REQUEST), body=None), 400),
    (APIConnectionError(request=REQUEST), 502),
])
def test_whisper_errors(client, monkeypatch, error, status):
    def fail(*_):
        raise error

    monkeypatch.setattr(api, "transcribe", fail)
    assert send(client).status_code == status


def test_nothing_heard(client, monkeypatch):
    monkeypatch.setattr(api, "transcribe", lambda *_: "")
    assert send(client).status_code == 400


def test_hourly_limit_is_per_user(client, monkeypatch):
    monkeypatch.setattr(api, "RECORDINGS_PER_HOUR", 2)
    assert [send(client).status_code for _ in range(3)] == [200, 200, 429]
    assert send(new_user("rahul@example.com")).status_code == 200
