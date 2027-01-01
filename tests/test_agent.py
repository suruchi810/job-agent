"""Tests with a fake LLM, so they are free and need no internet.  Run: python -m pytest"""
import json
from types import SimpleNamespace as NS

import httpx2
import pytest
from openai import BadRequestError

import agent as agent_module
import tools
from agent import JobAgent
from tools import TOOL_SCHEMAS, Toolbox, load_saved_jobs


class FakeLLM:
    """Returns prepared replies one by one (the last one repeats) and records what it was sent."""

    def __init__(self, *replies):
        self.replies, self.sent = list(replies), []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kwargs):
        self.sent.append(json.loads(json.dumps(kwargs["messages"])))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return NS(choices=[NS(message=reply)])


def say(text):
    return NS(content=text, tool_calls=None)


def use(*calls):
    return NS(content=None, tool_calls=[
        NS(id=f"c{i}", function=NS(name=name, arguments=args if isinstance(args, str) else json.dumps(args)))
        for i, (name, args) in enumerate(calls)
    ])


@pytest.fixture
def box(tmp_path, monkeypatch):
    report = {"match_score": 80, "verdict": "Good match", "matching_skills": ["Python"], "missing_skills": []}
    monkeypatch.setattr(tools, "analyze_resume", lambda *args: report)
    return Toolbox("Skills: Python", "key", "model", saved_file=tmp_path / "saved.json")


def make_agent(box, *replies):
    llm = FakeLLM(*replies)
    agent = JobAgent(box, TOOL_SCHEMAS, "key", "model", client=llm)
    agent.ask("hello")
    return agent, llm


def ids(result):
    return [job["id"] for job in result["jobs"]]


# ---------- Tools ----------
def test_search_ignores_capitals_and_filler_words(box):
    assert ids(box.search_jobs("react native")) == ["J1", "J3", "J10"]
    assert ids(box.search_jobs("React Native jobs")) == ["J1", "J3", "J10"]


def test_search_uses_whole_words(box):
    assert ids(box.search_jobs("java")) == ["J8"]  # not JavaScript


def test_search_by_location(box):
    assert ids(box.search_jobs("Bhilai")) == ["J2", "J4", "J6", "J9"]
    assert ids(box.search_jobs("python raipur")) == ["J5"]


def test_search_falls_back_to_some_words(box):
    result = box.search_jobs("langgraph wizard")
    assert result["match_type"] == "some words only" and ids(result) == ["J7"]


def test_search_nothing_found_and_empty(box):
    assert box.search_jobs("plumber")["jobs"] == []
    assert "error" in box.run("search_jobs", {"keyword": "jobs"})


def test_wrong_tool_id_or_input_becomes_error(box):
    for name, args in [("fly", {}), ("match_score", {"job_id": "J99"}), ("match_score", {"wrong": 1})]:
        assert "error" in box.run(name, args)


def test_save_needs_score_and_skips_duplicates(box):
    request = {"job_id": "J2", "reason": "fits"}
    assert "error" in box.run("save_job", request)
    box.match_score("j2")
    assert box.run("save_job", request)["status"] == "saved"
    assert box.run("save_job", request)["status"] == "already saved"
    saved = load_saved_jobs(box.saved_file)
    assert len(saved) == 1 and saved[0]["score"] == 80


# ---------- Agent loop ----------
def test_greeting_uses_no_tool(box):
    agent, _ = make_agent(box, say("Hi!"))
    assert list(agent.run()) == [{"type": "answer", "text": "Hi!"}]


def test_tool_results_go_back_to_llm(box):
    agent, llm = make_agent(box, use(("read_resume", {}), ("search_jobs", {"keyword": "python"})), say("done"))
    assert [step["type"] for step in agent.run()] == ["tool", "tool", "answer"]
    last = llm.sent[1]
    assert [m["role"] for m in last[-3:]] == ["assistant", "tool", "tool"]
    assert [m["tool_call_id"] for m in last[-2:]] == ["c0", "c1"]


@pytest.mark.parametrize("approved", [True, False])
def test_saving_waits_for_the_user(box, approved):
    box.match_score("J2")
    agent, _ = make_agent(box, use(("save_job", {"job_id": "J2", "reason": "fits"})), say("ok"))
    assert [step["type"] for step in agent.run()] == ["approval"]
    assert load_saved_jobs(box.saved_file) == []
    with pytest.raises(RuntimeError):
        agent.ask("something else")
    agent.decide(approved)
    assert [step["type"] for step in agent.run()] == ["tool", "answer"]
    assert len(load_saved_jobs(box.saved_file)) == (1 if approved else 0)


def test_each_save_needs_its_own_approval(box):
    save = lambda job_id: ("save_job", {"job_id": job_id, "reason": "fits"})
    agent, _ = make_agent(box, use(save("J1"), save("J2")), say("ok"))
    list(agent.run())
    agent.decide(True)
    assert [step["type"] for step in agent.run()] == ["tool", "approval"]


def test_bad_json_input_does_not_crash(box):
    agent, _ = make_agent(box, use(("search_jobs", "{oops")), say("sorry"))
    steps = list(agent.run())
    assert "error" in steps[0]["output"] and steps[-1]["type"] == "answer"


def test_endless_loop_is_stopped(box):
    agent, llm = make_agent(box, use(("search_jobs", {"keyword": "python"})))
    steps = list(agent.run())
    assert len(llm.sent) == agent_module.MAX_LLM_CALLS
    assert "stopped" in steps[-1]["text"]


def bad_request(text):
    response = httpx2.Response(400, request=httpx2.Request("POST", "http://test"))
    return BadRequestError(text, response=response, body=None)


@pytest.mark.parametrize("text", ["code: tool_use_failed", "Parsing failed. See 'failed_generation' for more details."])
def test_broken_model_output_is_retried(box, text):
    agent, llm = make_agent(box, bad_request(text), say("done"))
    assert list(agent.run())[-1]["text"] == "done"
    assert len(llm.sent) == 2


def test_other_bad_requests_are_not_retried(box):
    agent, llm = make_agent(box, bad_request("model not found"), say("done"))
    with pytest.raises(BadRequestError):
        list(agent.run())
    assert len(llm.sent) == 1


def test_empty_reply_is_retried(box):
    agent, llm = make_agent(box, say(""), say("done"))
    assert list(agent.run())[-1]["text"] == "done"
    assert len(llm.sent) == 2


def test_always_empty_reply_gives_a_message(box):
    agent, llm = make_agent(box, say(""))
    assert "try again" in list(agent.run())[-1]["text"]
    assert len(llm.sent) == 3


def test_daily_limit_during_a_tool_can_be_continued(box, monkeypatch):
    agent, _ = make_agent(box, use(("match_score", {"job_id": "J2"})), say("done"))
    works = tools.analyze_resume

    def finished(*args):
        raise tools.DailyLimitError("limit")

    monkeypatch.setattr(tools, "analyze_resume", finished)
    with pytest.raises(tools.DailyLimitError):
        list(agent.run())
    monkeypatch.setattr(tools, "analyze_resume", works)
    assert [step["type"] for step in agent.run()] == ["tool", "answer"]


def test_technical_ai_errors_are_hidden(box, monkeypatch):
    def broken(*args):
        raise bad_request("secret organization id")

    monkeypatch.setattr(tools, "analyze_resume", broken)
    assert "secret" not in box.run("match_score", {"job_id": "J2"})["error"]
