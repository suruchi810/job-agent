"""Finds real, current jobs in India with the JSearch API (it collects public job posts from many job sites).

Rule: never mislead the user. If the API has no job in the place the user asked for, we return nothing.
We never fill the gap with jobs from another city or with made-up ones.

Free key (200 searches a month): https://app.openwebninja.com/api/jsearch
"""
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request

URL = "https://api.openwebninja.com/jsearch/search-v2"
CACHE_SECONDS = 6 * 60 * 60  # the same search within 6 hours uses no new request
MAX_JOBS = 6                 # every job is resent to the LLM many times, so keep the list short
MAX_SKILLS = 8

# Cities with two names. Job sites use both.
OTHER_NAMES = {
    "bangalore": "bengaluru", "bengaluru": "bangalore", "gurgaon": "gurugram", "gurugram": "gurgaon",
    "bombay": "mumbai", "mumbai": "bombay", "calcutta": "kolkata", "madras": "chennai",
}
# Skills we look for in the job text, because the API does not list them separately.
SKILLS = (
    "React Native", "React.js", "React", "Next.js", "Angular", "Vue", "Redux", "JavaScript", "TypeScript", "Node.js",
    "Express", "HTML", "CSS", "Flutter", "Dart", "Kotlin", "Swift", "Java", "Android", "iOS", "Firebase", "Python",
    "Django", "Flask", "FastAPI", "Golang", "PHP", "Laravel", "C++", "C#", ".NET", "SQL", "MySQL", "PostgreSQL",
    "MongoDB", "Redis", "GraphQL", "REST API", "Git", "Docker", "Kubernetes", "AWS", "Azure", "GCP", "CI/CD", "Pandas",
    "NumPy", "PyTorch", "TensorFlow", "scikit-learn", "Machine Learning", "LLM", "RAG", "LangChain", "LangGraph",
    "Power BI", "Tableau",
)
# "3-6 years", "5+ years", "2 yrs"
MAX_YEARS = 20  # more than this is a typing mistake in the job post, for example "37 years" for "3-7 years"
YEARS = re.compile(r"(\d{1,2})\s*(?:(?:[-\u2010-\u2015\u2212]|to)\s*(\d{1,2}))?\s*\+?\s*(?:years?|yrs?)", re.IGNORECASE)
_cache = {}  # (role, place) -> (time, jobs)


class JobSearchError(Exception):
    """The job service did not work. This is different from "no jobs found"."""


def _fetch(api_key, params):
    """One request to the API. Returns its JSON as a dictionary."""
    request = urllib.request.Request(
        f"{URL}?{urllib.parse.urlencode(params)}", headers={"x-api-key": api_key, "User-Agent": "job-agent"}
    )
    try:
        with urllib.request.urlopen(request, timeout=40) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        print(f"Job search error: HTTP {error.code}")  # details stay on the server
        if error.code == 429:
            raise JobSearchError("The free job search limit is finished for now. Tell the user to try later.")
        raise JobSearchError("The job search service did not accept the request. Tell the user it is not working now.")
    except (OSError, ValueError) as error:
        print(f"Job search error: {error}")
        raise JobSearchError("Could not reach the job search service. Tell the user to try again later.")


def find_experience(text):
    """The first "N years" that is about experience. So "20 years in business" is not taken."""
    for match in YEARS.finditer(text):
        nearby = text[max(0, match.start() - 30):match.end() + 60].lower()
        if "experience" in nearby or "years of hands-on" in nearby:
            low, high = match.groups()
            if int(high or low) > MAX_YEARS:
                continue
            return f"{low}-{high} years" if high else f"{low}+ years"
    return "Not mentioned"


def find_skills(text):
    """Known skills in the text, as whole words: "Java" is not found inside "JavaScript"."""
    found = [skill for skill in SKILLS if re.search(rf"(?<![\w.]){re.escape(skill)}s?(?![\w+#])", text, re.IGNORECASE)]
    return [skill for skill in found if not (skill == "React" and ("React Native" in found or "React.js" in found))]


def _clean(raw):
    """Keep only what we need from one API result, always in the same format."""
    description = raw.get("job_description") or ""
    link = str(raw.get("job_apply_link") or "")
    place = [raw.get("job_city"), raw.get("job_state")]
    return {
        "uid": raw.get("job_uid") or raw.get("job_id"),
        "title": raw.get("job_title"),
        "company": raw.get("employer_name") or "Company not mentioned",
        "location": ", ".join(part for part in place if part) or raw.get("job_location") or "India",
        "remote": bool(raw.get("job_is_remote")),
        "experience": find_experience(description),
        "skills": find_skills(f"{raw.get('job_title')} {description}")[:MAX_SKILLS],
        "posted": raw.get("job_posted_at") or "Date not mentioned",
        "source": raw.get("job_publisher") or "",
        "apply_link": link if link.startswith(("https://", "http://")) else "",  # never a javascript: link
        "description": description,
    }


def _is_in(raw, place):
    """Is this job really in the place the user asked for? The API sometimes adds jobs from other cities."""
    if str(raw.get("job_country") or "IN").upper() != "IN":
        return False
    if place == "india":
        return True
    if place == "remote":
        return bool(raw.get("job_is_remote"))
    text = " ".join(str(raw.get(field) or "") for field in ("job_city", "job_state", "job_location")).lower()
    return any(name in text for name in (place, OTHER_NAMES.get(place)) if name)


class JobSearch:
    def __init__(self, api_key):
        self.api_key = api_key

    def search(self, role, location):
        """Real jobs for this role in this place. An empty list means there are none."""
        if not self.api_key:
            raise JobSearchError("Job search is not set up yet: JSEARCH_API_KEY is missing. Tell the user.")
        role = " ".join(role.lower().split())
        place = " ".join(location.lower().split(",")[0].split()) or "india"
        saved_at, jobs = _cache.get((role, place), (0, None))
        if jobs is not None and time.time() - saved_at < CACHE_SECONDS:
            return jobs

        params = {"query": f"{role} jobs in {place}", "country": "in", "language": "en", "date_posted": "month"}
        if place == "remote":
            params.update(query=f"{role} jobs in india", work_from_home="true")
        found = (_fetch(self.api_key, params).get("data") or {}).get("jobs") or []
        jobs = [_clean(raw) for raw in found if _is_in(raw, place)]
        jobs = [job for job in jobs if job["uid"] and job["title"]][:MAX_JOBS]
        _cache[(role, place)] = (time.time(), jobs)
        return jobs
