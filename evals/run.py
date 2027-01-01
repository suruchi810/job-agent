"""Evals: ask the real agent fixed questions and check its behaviour.

    python -m evals.run                     all cases (about 15 minutes on the free plan)
    python -m evals.run save-refused ...    only these cases
    python -m evals.run --failed            only the cases that did not pass last time

The LLM is real, the jobs are fixed (jobs.py), and nothing is saved in the app's database.
"""
import json
import sys
import time
import tomllib
from pathlib import Path

from openai import OpenAIError

import job_search
import models
from agent import JobAgent
from analyzer import extract_text_from_pdf
from cover_letter import write_cover_letter
from evals.cases import CASES, LetterCase
from evals.checks import ALWAYS, Run, letter_problems
from evals.jobs import search
from tools import TOOL_SCHEMAS, Toolbox

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "evals" / "results.json"
CANDIDATE = "Priya Sharma"  # the name in the sample resume
PLACES = ["Bhilai", "Raipur", "India"]


class MemoryJobs:
    """Saved jobs for one eval. They are forgotten afterwards."""

    def __init__(self):
        self.jobs = []

    def add(self, job):
        self.jobs.append(job)
        return True


def use_fixed_jobs(case):
    """Replace only the internet request. The rest of job_search.py stays real."""
    def fetch(api_key, params):
        if not case.search_works:
            raise job_search.JobSearchError("Could not reach the job search service. Tell the user to try again later.")
        return {"data": {"jobs": search(case.jobs, params["query"])}}
    job_search._cache.clear()
    job_search._fetch = fetch


def run_chat(case, resume, api_key, client=None):
    """Have the whole chat with the agent and write down what happened."""
    use_fixed_jobs(case)
    store, run = MemoryJobs(), Run()
    toolbox = Toolbox(resume, api_key, models.MODELS[0], job_search.JobSearch("eval"), store, lambda: PLACES)
    agent = JobAgent(toolbox, TOOL_SCHEMAS, api_key, models.MODELS[0], client=client)
    for message in case.messages:
        agent.ask(message)
        waiting = True
        while waiting:
            waiting = False
            for step in agent.run():
                if step["type"] == "tool":
                    run.steps.append(step)
                elif step["type"] == "approval":
                    run.approvals.append(step["input"])
                    agent.decide(case.approve)
                    waiting = True
                else:
                    run.answer = step["text"]
    run.language, run.saved, run.jobs, run.scores = agent.language, store.jobs, toolbox.jobs, toolbox.scores
    return run


def run_case(case, resume, api_key):
    """Returns the problems found (an empty list means passed) and the text to show."""
    if isinstance(case, LetterCase):
        try:
            letter = write_cover_letter(resume, job_search._clean(case.job), api_key, models.MODELS[0])
        except ValueError as error:
            return [str(error)], "", []
        return letter_problems(letter, resume, CANDIDATE), letter, []
    run = run_chat(case, resume, api_key)
    problems = [problem for check in [*ALWAYS, *case.checks] if (problem := check(run))]
    return problems, run.answer, [f"{step['name']}({json.dumps(step['input'], ensure_ascii=False)})" for step in run.steps]


def model_in_use():
    """The model that answers now. It changes when a free daily limit is finished, and another model behaves differently."""
    return next((model for model in models.MODELS if models._resting_until.get(model, 0) <= time.time()), "none")


def choose_cases(arguments, old):
    if "--failed" in arguments:
        return [case for case in CASES if old.get(case.name, {}).get("status") != "passed"]
    unknown = set(arguments) - {case.name for case in CASES}
    if unknown:
        sys.exit(f"Unknown case: {', '.join(sorted(unknown))}. Available: {', '.join(case.name for case in CASES)}")
    return [case for case in CASES if not arguments or case.name in arguments]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    api_key = tomllib.loads((ROOT / ".streamlit" / "secrets.toml").read_text(encoding="utf-8"))["GROQ_API_KEY"]
    resume = extract_text_from_pdf(ROOT / "sample" / "sample_resume.pdf")
    results = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    cases = choose_cases(sys.argv[1:], results)

    for number, case in enumerate(cases, 1):
        started = time.time()
        try:
            problems, answer, steps = run_case(case, resume, api_key)
            status = "failed" if problems else "passed"
        except (OpenAIError, models.DailyLimitError) as error:
            # The AI service did not work. That says nothing about the agent, so it is not counted as a failure.
            problems, answer, steps, status = [str(error)[:300]], "", [], "not run"
        results[case.name] = {"status": status, "problems": problems, "answer": answer, "steps": steps, "model": model_in_use(),
                              "seconds": round(time.time() - started)}
        RESULTS.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[{number}/{len(cases)}] {status.upper():8} {case.name} ({results[case.name]['seconds']} s, {model_in_use()})", flush=True)
        for problem in problems:
            print(f"           - {problem}", flush=True)

    now = [results[case.name]["status"] for case in cases]
    print(f"\n{now.count('passed')} passed, {now.count('failed')} failed, {now.count('not run')} not run. Answers: {RESULTS}")
    sys.exit(0 if now.count("passed") == len(now) else 1)


if __name__ == "__main__":
    main()
