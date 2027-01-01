import httpx2
import pytest
from openai import RateLimitError

import models
from models import MODELS, DailyLimitError, call_with_fallback


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(models, "_resting_until", {})


def limit(text):
    return RateLimitError(text, response=httpx2.Response(429, request=httpx2.Request("POST", "http://test")), body=None)


def fake(finished, tried, text="requests per day (RPD)"):
    def call(model):
        tried.append(model)
        if model in finished:
            raise limit(text)
        return model
    return call


def test_moves_to_next_model_and_remembers():
    tried = []
    call = fake({MODELS[0]}, tried)
    assert call_with_fallback(MODELS[0], call) == MODELS[1]
    assert call_with_fallback(MODELS[0], call) == MODELS[1]
    assert tried == [MODELS[0], MODELS[1], MODELS[1]]


def test_all_finished():
    with pytest.raises(DailyLimitError):
        call_with_fallback(MODELS[0], fake(set(MODELS), []))


def test_minute_limit_waits_and_does_not_switch(monkeypatch):
    tried, waits = [], []
    monkeypatch.setattr(models.time, "sleep", waits.append)
    with pytest.raises(RateLimitError):
        call_with_fallback(MODELS[0], fake(set(MODELS), tried, "tokens per minute (TPM). Please try again in 592.5ms."))
    assert tried == [MODELS[0]] * 4 and waits == [1.5925] * 3


@pytest.mark.parametrize("text, seconds", [("in 592.5ms", 1.5925), ("in 7.5s", 8.5), ("in 1m3s", 64), ("in 9m0s", 65), ("later", 10)])
def test_waiting_time(text, seconds):
    assert models._seconds_to_wait(f"Please try again {text}.") == pytest.approx(seconds)
