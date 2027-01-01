"""The tools the agent can use.

Two things live here:
  1. TOOL_SCHEMAS: descriptions the LLM reads to decide WHICH tool to use and WHAT to send.
  2. Toolbox: the real Python functions. The LLM never runs them; our code does.
"""
import json
import re
from datetime import date
from pathlib import Path

from openai import OpenAIError

from analyzer import analyze_resume
from models import DailyLimitError, call_with_fallback

FOLDER = Path(__file__).parent
JOBS_FILE = FOLDER / "jobs.json"
SAVED_FILE = FOLDER / "saved_jobs.json"
MAX_RESUME_CHARS = 6000  # the resume is resent with every LLM call, so keep it short
IGNORED_WORDS = {"job", "jobs", "role", "roles", "in", "for", "a", "the", "and"}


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
        "Search the job list by skill, title or location. Locations: Bhilai, Raipur, or India (anywhere in India).",
        {"keyword": {"type": "string", "description": "A short search, for example 'react native' or 'python raipur'"}},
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


def split_words(text):
    """'React.js Developer' -> {'react', 'js', 'developer'}. Lowercase, so capitals don't matter."""
    return set(re.findall(r"[a-z0-9+#]+", text.lower()))


class Toolbox:
    """Holds the tools and the data they need.

    The LLM only sends small values such as a job id. The resume, API key and scores
    stay here, so the LLM cannot change them.
    """

    def __init__(self, resume_text, api_key, model, saved_jobs=None, jobs_file=JOBS_FILE):
        self.resume_text = resume_text
        self.api_key = api_key
        self.model = model
        self.saved_jobs = saved_jobs or FileJobs()
        self.jobs = json.loads(Path(jobs_file).read_text(encoding="utf-8"))
        self.scores = {}  # job id -> score, filled by match_score
        self.tools = {
            "read_resume": self.read_resume,
            "search_jobs": self.search_jobs,
            "match_score": self.match_score,
            "save_job": self.save_job,
        }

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
        for job in self.jobs:
            if job["id"].lower() == str(job_id).strip().lower():
                return job
        raise ToolError(f"No job with id '{job_id}'. Use an id returned by search_jobs.")

    # ---------- The four tools ----------
    def read_resume(self):
        if not self.resume_text.strip():
            raise ToolError("No resume was given. Ask the user to add one.")
        return {"resume": self.resume_text[:MAX_RESUME_CHARS]}

    def search_jobs(self, keyword):
        """Jobs containing every search word. If there are none, jobs containing at least one."""
        wanted = split_words(keyword) - IGNORED_WORDS
        if not wanted:
            raise ToolError("The keyword is empty. Send a skill, title or location.")

        full, partial = [], []
        for job in self.jobs:
            words = split_words(" ".join([job["title"], job["location"], *job["skills"]]))
            found = len(wanted & words)
            if found == len(wanted):
                full.append(job)
            elif found:
                partial.append((found, job))

        partial.sort(key=lambda pair: pair[0], reverse=True)
        jobs = full or [job for _, job in partial]
        if not jobs:
            return {"jobs": [], "note": "No jobs found. Try a different or shorter keyword."}
        fields = ("id", "title", "location", "experience", "skills")
        return {
            "match_type": "all words" if full else "some words only",
            "jobs": [{field: job[field] for field in fields} for job in jobs],
        }

    def match_score(self, job_id):
        """Reuses the Resume Analyzer project: its AI compares the resume with the job."""
        job = self.get_job(job_id)
        if not self.resume_text.strip():
            raise ToolError("No resume was given. Ask the user to add one.")
        job_text = (
            f"{job['title']} ({job['location']})\n"
            f"Experience: {job['experience']}\nRequired: {', '.join(job['skills'])}\n{job['description']}"
        )
        report = call_with_fallback(
            self.model, lambda model: analyze_resume(self.resume_text, job_text, self.api_key, model)
        )
        self.scores[job["id"]] = report["match_score"]
        fields = ("match_score", "verdict", "matching_skills", "missing_skills")
        return {"job_id": job["id"], **{field: report[field] for field in fields}}

    def save_job(self, job_id, reason):
        """The score comes from our own records, not from the LLM, so it cannot be made up."""
        job = self.get_job(job_id)
        if job["id"] not in self.scores:
            raise ToolError(f"Job {job['id']} has no score yet. Call match_score first.")
        added = self.saved_jobs.add({
            "id": job["id"], "title": job["title"], "location": job["location"],
            "score": self.scores[job["id"]], "reason": str(reason), "saved_on": date.today().isoformat(),
        })
        return {"status": "saved" if added else "already saved", "job_id": job["id"]}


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
