"""The tools the agent can use.

Two things live here:
  1. TOOL_SCHEMAS: descriptions the LLM reads to decide WHICH tool to use and WHAT to send.
  2. Toolbox: the real Python functions. The LLM never runs them; our code does.
"""
import json
from datetime import date
from pathlib import Path

from openai import OpenAIError

from analyzer import analyze_resume
from job_search import MAX_JOBS
from models import DailyLimitError, call_with_fallback

FOLDER = Path(__file__).parent
SAVED_FILE = FOLDER / "saved_jobs.json"
MAX_RESUME_CHARS = 6000  # the resume is resent with every LLM call, so keep it short
MAX_JOB_CHARS = 5000     # some job posts are very long
MAX_SEARCHES = 2         # per question, because the free plan has only 200 searches a month
DEFAULT_PLACES = ["Bhilai", "Raipur", "India"]  # where to look, in this order, until the user changes the list
ENOUGH_JOBS = 5          # stop looking in the next place when we have this many jobs to compare


def _schema(name, description, properties=None):
    """Build one tool description in the format the API expects. Every input is required."""
    properties = properties or {}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": list(properties)},
        },
    }


JOB_ID = {"type": "string", "description": "The job id from search_jobs, for example J3"}

TOOL_SCHEMAS = [
    _schema("read_resume", "Read the user's resume text. Use it to learn their skills."),
    _schema(
        "search_jobs",
        "Search real, current job posts in India. With location 'Any' it looks in the user's own list of places, "
        "in their order. With a named place it returns only jobs in that place, or none.",
        {
            "role": {"type": "string", "description": "A job title or one main skill, for example 'react native developer'"},
            "location": {
                "type": "string",
                "description": "'Any' if the user named no place. Otherwise the place they named, in English: a city, a state, "
                "'India' or 'Remote'.",
            },
        },
    ),
    _schema("match_score", "Score how well the user's resume matches one job (0-100).", {"job_id": JOB_ID}),
    _schema(
        "save_job",
        "Save one job to the user's list. Score it with match_score first. The user is asked for permission.",
        {"job_id": JOB_ID, "reason": {"type": "string", "description": "One sentence: why this job fits the user"}},
    ),
]


class ToolError(Exception):
    """A problem the LLM can read and react to, for example a wrong job id."""


class Toolbox:
    """Holds the tools and the data they need.

    The LLM only sends small values such as a job id. The resume, API key and scores
    stay here, so the LLM cannot change them.
    """

    def __init__(self, resume_text, api_key, model, job_search, saved_jobs=None, get_places=lambda: DEFAULT_PLACES):
        self.resume_text = resume_text
        self.api_key = api_key
        self.model = model
        self.saved_jobs = saved_jobs or FileJobs()
        self.job_search = job_search
        self.get_places = get_places  # asked again for every search, so a change works at once
        self.jobs = {}    # short id such as "J1" -> job, filled by search_jobs
        self.ids = {}     # the job's real id -> short id
        self.scores = {}  # short id -> score, filled by match_score
        self.searches_left = MAX_SEARCHES
        self.tools = {
            "read_resume": self.read_resume,
            "search_jobs": self.search_jobs,
            "match_score": self.match_score,
            "save_job": self.save_job,
        }

    def state(self):
        """What the tools remember, for saving the chat. The API key is not part of it."""
        return {"jobs": self.jobs, "ids": self.ids, "scores": self.scores, "searches_left": self.searches_left}

    def load_state(self, state):
        for field, value in state.items():
            setattr(self, field, value)

    def new_question(self):
        self.searches_left = MAX_SEARCHES

    def run(self, name, arguments):
        """Run one tool. Errors become a normal result, so the agent can try another way."""
        try:
            if name not in self.tools:
                raise ToolError(f"Unknown tool '{name}'. Available: {', '.join(self.tools)}")
            return self.tools[name](**arguments)
        except DailyLimitError:
            raise  # the LLM cannot fix this, so the user must be told
        except OpenAIError as error:
            print(f"AI service error in {name}: {error}")  # technical details stay on the server
            return {"error": "The AI service did not answer this time. Try this tool once more."}
        except Exception as error:
            return {"error": str(error)}

    def get_job(self, job_id):
        """Returns our short id and the job. Only jobs found by search_jobs exist here, so none can be invented."""
        job_id = str(job_id).strip().upper()
        if job_id not in self.jobs:
            raise ToolError(f"No job with id '{job_id}'. Use an id returned by search_jobs.")
        return job_id, self.jobs[job_id]

    # ---------- The four tools ----------
    def read_resume(self):
        if not self.resume_text.strip():
            raise ToolError("No resume was given. Ask the user to add one.")
        return {"resume": self.resume_text[:MAX_RESUME_CHARS]}

    def search_jobs(self, role, location):
        """Real jobs only. If there are none, we say so instead of showing something else."""
        role, location = str(role).strip(), str(location).strip()
        if not role:
            raise ToolError("The role is empty. Send a job title or skill.")
        if self.searches_left == 0:
            raise ToolError(f"Only {MAX_SEARCHES} searches are allowed per question. Answer with what you have.")
        self.searches_left -= 1

        places = self.get_places() if location.lower() in ("", "any") else (location,)
        found, searched = {}, {}  # found: real id -> job, so a job found in two places is listed once
        place_of = {}
        for place in places:
            new = {job["uid"]: job for job in self.job_search.search(role, place) if job["uid"] not in found}
            found.update(new)
            place_of.update(dict.fromkeys(new, place))
            searched[place] = len(new)
            if len(found) >= ENOUGH_JOBS:
                break
        found = list(found.values())[:MAX_JOBS]
        if not found:
            note = f"No current {role} jobs found in {', '.join(places)}. Tell the user honestly."
            return {"jobs": [], "searched": searched, "note": note}
        for job in found:
            if job["uid"] not in self.ids:
                self.ids[job["uid"]] = f"J{len(self.ids) + 1}"  # a short id is easier for the LLM than the real one
                self.jobs[self.ids[job["uid"]]] = job
        fields = ("uid", "title", "company", "location", "remote", "experience", "skills", "posted", "source", "apply_link")
        jobs = [
            {"id": self.ids[job["uid"]], "place": place_of[job["uid"]], **{field: job[field] for field in fields}}
            for job in found
        ]
        return {"jobs": jobs, "searched": searched}

    def match_score(self, job_id):
        """Reuses the Resume Analyzer project: its AI compares the resume with the job."""
        job_id, job = self.get_job(job_id)
        if not self.resume_text.strip():
            raise ToolError("No resume was given. Ask the user to add one.")
        job_text = (
            f"{job['title']} ({job['location']})\n"
            f"Experience: {job['experience']}\nRequired: {', '.join(job['skills'])}\n{job['description'][:MAX_JOB_CHARS]}"
        )
        report = call_with_fallback(
            self.model, lambda model: analyze_resume(self.resume_text, job_text, self.api_key, model)
        )
        self.scores[job_id] = report["match_score"]
        fields = ("match_score", "verdict", "matching_skills", "missing_skills")
        return {"job_id": job_id, **{field: report[field] for field in fields}}

    def save_job(self, job_id, reason):
        """The score comes from our own records, not from the LLM, so it cannot be made up."""
        job_id, job = self.get_job(job_id)
        if job_id not in self.scores:
            raise ToolError(f"Job {job_id} has no score yet. Call match_score first.")
        return self._save(job_id, job, str(reason))

    def save_by_user(self, job_id):
        """The user pressed Save in the app. No LLM and no score needed."""
        job_id, job = self.get_job(job_id)
        return self._save(job_id, job, "Saved by you")

    def _save(self, job_id, job, reason):
        added = self.saved_jobs.add({
            "id": job["uid"], "title": job["title"], "company": job["company"], "location": job["location"],
            "apply_link": job["apply_link"], "score": self.scores.get(job_id), "reason": reason,
            "saved_on": date.today().isoformat(), "description": job["description"][:MAX_JOB_CHARS],
        })
        return {"status": "saved" if added else "already saved", "job_id": job_id}


class FileJobs:
    """Saved jobs in one local file, for the terminal and Streamlit versions (one user, no login).

    The API uses UserJobs in database.py instead. Both have load() and add(), so the tools don't care which one it is.
    """

    def __init__(self, path=SAVED_FILE):
        self.path = Path(path)

    def load(self):
        return json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else []

    def add(self, job):
        """Returns False if the job was already saved."""
        saved = self.load()
        if any(item["id"] == job["id"] for item in saved):
            return False
        self.path.write_text(json.dumps([*saved, job], indent=2, ensure_ascii=False), encoding="utf-8")
        return True
