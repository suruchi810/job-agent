"""Tests with a fake LLM, so they are free and need no internet.  Run: python -m pytest"""
import json
from types import SimpleNamespace as NS

import httpx2
import pytest
from openai import BadRequestError

import agent as agent_module
import tools
from agent import JobAgent
from language import find_language
from tools import TOOL_SCHEMAS, FileJobs, Toolbox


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


PYTHON = {"role": "python", "location": "Bhilai"}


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
    return Toolbox("Skills: Python", "key", "model", FakeSearch(), FileJobs(tmp_path / "saved.json"))


class FakeSearch:
    """Two jobs for every search."""

    def __init__(self):
        self.jobs = [{
            "uid": f"real-{n}", "title": f"Python Developer {n}", "company": f"Company {n}", "location": "Bhilai",
            "remote": False, "experience": "Fresher", "skills": ["Python"], "posted": "2 days ago", "source": "LinkedIn",
            "apply_link": f"https://jobs.example/{n}", "description": "Write Python.",
        } for n in (1, 2)]

    def search(self, role, location):
        return self.jobs


def make_agent(box, *replies):
    llm = FakeLLM(*replies)
    agent = JobAgent(box, TOOL_SCHEMAS, "key", "model", client=llm)
    agent.ask("hello")
    return agent, llm


# ---------- Tools ----------
def test_search_gives_short_ids_that_stay_the_same(box):
    jobs = box.search_jobs("python", "Bhilai")["jobs"]
    assert [job["id"] for job in jobs] == ["J1", "J2"] and jobs[0]["company"] == "Company 1"
    assert [job["id"] for job in box.search_jobs("python again", "Bhilai")["jobs"]] == ["J1", "J2"]
    assert "description" not in jobs[0]


def test_no_jobs_shows_nothing(box):
    box.job_search.jobs = []
    result = box.search_jobs("plumber", "Bhilai")
    assert result["jobs"] == [] and "No current plumber jobs found in Bhilai" in result["note"]


def test_places_are_searched_in_order(box):
    asked = []
    found = {"Bhilai": [], "Raipur": ["r1"], "India": ["r1", "i1", "i2"]}
    job = box.job_search.jobs[0]

    def search(role, place):
        asked.append(place)
        return [{**job, "uid": uid, "title": uid} for uid in found[place]]

    box.job_search.search = search
    result = box.search_jobs("python", "Any")
    assert [job["title"] for job in result["jobs"]] == ["r1", "i1", "i2"]  # Raipur first, and listed once
    assert result["searched"] == {"Bhilai": 0, "Raipur": 1, "India": 2}
    assert [job["place"] for job in result["jobs"]] == ["Raipur", "India", "India"]

    found["Bhilai"], asked[:] = ["b1", "b2", "b3", "b4", "b5"], []
    assert box.search_jobs("python", "any")["searched"] == {"Bhilai": 5} and asked == ["Bhilai"]


def test_the_users_own_places_are_used(box):
    asked = []
    box.job_search.search = lambda role, place: asked.append(place) or []
    box.get_places = lambda: ["Pune", "Nagpur"]
    assert "Pune, Nagpur" in box.search_jobs("python", "Any")["note"] and asked == ["Pune", "Nagpur"]


def test_a_named_place_is_the_only_one_searched(box):
    asked = []
    box.job_search.search = lambda role, place: asked.append(place) or []
    assert box.search_jobs("python", "Bhilai")["jobs"] == [] and asked == ["Bhilai"]


def test_searches_are_limited_per_question(box):
    for _ in range(tools.MAX_SEARCHES):
        assert "jobs" in box.run("search_jobs", {"role": "python", "location": "India"})
    assert "error" in box.run("search_jobs", {"role": "python", "location": "India"})
    box.new_question()
    assert "jobs" in box.run("search_jobs", {"role": "python", "location": "India"})


def test_wrong_tool_id_or_input_becomes_error(box):
    for name, args in [("fly", {}), ("match_score", {"job_id": "J99"}), ("match_score", {"wrong": 1}),
                       ("search_jobs", {"role": " ", "location": "India"})]:
        assert "error" in box.run(name, args)


def test_save_needs_score_and_skips_duplicates(box):
    box.search_jobs("python", "Bhilai")
    request = {"job_id": "J2", "reason": "fits"}
    assert "error" in box.run("save_job", request)
    box.match_score("j2")
    assert box.run("save_job", request)["status"] == "saved"
    assert box.run("save_job", request)["status"] == "already saved"
    saved = box.saved_jobs.load()
    assert len(saved) == 1 and saved[0]["score"] == 80
    assert saved[0]["id"] == "real-2" and saved[0]["apply_link"] == "https://jobs.example/2"


# ---------- Agent loop ----------
def test_greeting_uses_no_tool(box):
    agent, _ = make_agent(box, say("Hi!"))
    assert list(agent.run()) == [{"type": "answer", "text": "Hi!"}]


def test_tool_results_go_back_to_llm(box):
    agent, llm = make_agent(box, use(("read_resume", {}), ("search_jobs", PYTHON)), say("done"))
    assert [step["type"] for step in agent.run()] == ["tool", "tool", "answer"]
    last = llm.sent[1]
    assert [m["role"] for m in last[-3:]] == ["assistant", "tool", "tool"]
    assert [m["tool_call_id"] for m in last[-2:]] == ["c0", "c1"]


def test_links_go_to_the_app_but_not_to_the_llm(box):
    agent, llm = make_agent(box, use(("search_jobs", PYTHON)), say("done"))
    steps = list(agent.run())
    assert steps[0]["output"]["jobs"][0]["apply_link"] == "https://jobs.example/1"
    assert "jobs.example" not in json.dumps(llm.sent) and "real-1" not in json.dumps(llm.sent)


@pytest.mark.parametrize("approved", [True, False])
def test_saving_waits_for_the_user(box, approved):
    box.search_jobs("python", "Bhilai")
    box.match_score("J2")
    agent, _ = make_agent(box, use(("save_job", {"job_id": "J2", "reason": "fits"})), say("ok"))
    assert [step["type"] for step in agent.run()] == ["approval"]
    assert box.saved_jobs.load() == []
    with pytest.raises(RuntimeError):
        agent.ask("something else")
    agent.decide(approved)
    assert [step["type"] for step in agent.run()] == ["tool", "answer"]
    assert len(box.saved_jobs.load()) == (1 if approved else 0)


def test_each_save_needs_its_own_approval(box):
    box.search_jobs("python", "Bhilai")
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
    agent, llm = make_agent(box, use(("search_jobs", PYTHON)))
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


def test_answer_in_the_wrong_letters_is_asked_again(box):
    agent, llm = make_agent(box, say("कृपया अपना रिज़्यूमे भेजें"), say("Here is your job"))  # the question is "hello"
    assert list(agent.run())[-1]["text"] == "Here is your job"
    assert "wrong language" in llm.sent[1][-1]["content"]
    assert "wrong language" not in json.dumps(agent.messages)  # the correction does not stay in the chat


def test_hinglish_answer_to_an_english_question_is_asked_again(box):
    agent, llm = make_agent(box, say("Aapke liye best job Python Developer hai."), say("The best job is Python Developer."))
    assert list(agent.run())[-1]["text"] == "The best job is Python Developer."
    assert "wrong language" in llm.sent[1][-1]["content"]


def test_hindi_answer_is_fine_for_a_hindi_question(box):
    agent, llm = make_agent(box, say("नमस्ते"))
    agent.ask("मेरे लिए नौकरी ढूँढो")
    assert list(agent.run())[-1]["text"] == "नमस्ते" and len(llm.sent) == 1


@pytest.mark.parametrize("text, language", [
    ("find best job for me", "English"), ("Which Python jobs are there in Raipur?", "English"), ("hi", "English"),
    ("Do you have a job for me to do?", "English"), ("Mere resume ke liye best job dhoondo", "Hinglish"),
    ("python ki job btao", "Hinglish"), ("मेरे लिए job ढूँढो", "Hindi"),
])
def test_language_is_found(text, language):
    assert find_language(text) == language


def test_the_llm_is_told_about_language_and_resume(box):
    agent, llm = make_agent(box, say("ok"))
    agent.ask("mere liye job dhoondo")
    list(agent.run())
    reminder = llm.sent[0][-1]["content"]
    assert "Hinglish" in reminder and "already uploaded" in reminder


def test_always_empty_reply_gives_a_message(box):
    agent, llm = make_agent(box, say(""))
    assert "try again" in list(agent.run())[-1]["text"]
    assert len(llm.sent) == 3


def test_daily_limit_during_a_tool_can_be_continued(box, monkeypatch):
    box.search_jobs("python", "Bhilai")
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
    box.search_jobs("python", "Bhilai")
    def broken(*args):
        raise bad_request("secret organization id")

    monkeypatch.setattr(tools, "analyze_resume", broken)
    assert "secret" not in box.run("match_score", {"job_id": "J2"})["error"]
