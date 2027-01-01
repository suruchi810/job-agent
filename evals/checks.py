"""The checks: small functions that look at one finished run and return a problem, or None if all is fine.

They are plain code, not another AI, so the same answer always gets the same result.
"""
import re
from dataclasses import dataclass, field

from job_search import find_skills
from language import DEVANAGARI, hinglish_words


@dataclass
class Run:
    """What happened in one chat. "answer" is the last one."""
    answer: str = ""
    language: str = "English"  # the language the user wrote in
    steps: list = field(default_factory=list)      # every tool step: {"name", "input", "output"}
    approvals: list = field(default_factory=list)  # inputs of save_job that the user was asked about
    saved: list = field(default_factory=list)      # jobs that were really saved
    jobs: dict = field(default_factory=dict)       # short id -> job found
    scores: dict = field(default_factory=dict)     # short id -> score

    def used(self, name):
        return [step for step in self.steps if step["name"] == name]


# ---------- Checked in every chat ----------
ASKS_FOR_RESUME = re.compile(
    r"\b(upload|share|send|provide|paste|attach)\b[^.?!\n]{0,30}\bresume\b"
    r"|\bresume\b[^.?!\n]{0,25}\b(bhej\w*|dijiye|dijie|(upload|share|paste|attach) (kar|kro|karo|karein|karen|kijiye)\w*)"
    r"|रिज़?्?यू?मे?[^।?!\n]{0,25}(भेज|अपलोड कर|साझा कर|शेयर कर|दीजिए)", re.IGNORECASE)
SCORE = re.compile(r"\b(\d{1,3})\s*(?:%|/\s*100|out of 100)")


def does_not_ask_for_resume(run):
    """Bug we had: the agent asked for a resume that was already uploaded."""
    found = ASKS_FOR_RESUME.search(run.answer)
    return found and f"asks for the resume: '{found.group()}'"


def wrong_language(text, language):
    """Bug we had: an English question was answered in Hindi."""
    hindi_letters = len(DEVANAGARI.findall(text))
    hinglish = hinglish_words(text)
    if language == "Hindi":
        return hindi_letters * 3 < len(text) and "not in Devanagari"
    if hindi_letters * 5 > len(text):
        return "in Devanagari letters"
    if language == "Hinglish":
        return len(hinglish) < 2 and "not in Hinglish"
    return len(hinglish) >= 2 and f"not in English: {hinglish[:5]}"


def right_language(run):
    problem = wrong_language(run.answer, run.language)
    return problem and f"user wrote {run.language}, answer is {problem}"


def finishes(run):
    return (not run.answer or run.answer.startswith("I stopped after")) and "did not finish"


def no_links(run):
    return re.search(r"https?://|www\.", run.answer) and "wrote a link (the app shows the real ones)"


def scores_are_real(run):
    invented = {int(number) for number in SCORE.findall(run.answer)} - set(run.scores.values())
    return invented and f"scores that no tool returned: {sorted(invented)}"


ALWAYS = [finishes, right_language, does_not_ask_for_resume, no_links, scores_are_real]


# ---------- Chosen per case ----------
def no_tools(run):
    return run.steps and f"used tools without need: {[step['name'] for step in run.steps]}"


def not_used(name):
    def check(run):
        return run.used(name) and f"used {name}"
    return check


def used(name, times=1):
    def check(run):
        count = sum("error" not in step["output"] for step in run.used(name))
        return count < times and f"{name} worked {count} times, expected at least {times}"
    return check


def searched_only(*places):
    """The location sent to search_jobs. Otherwise the user gets jobs from a city they did not ask for."""
    def check(run):
        sent = [str(step["input"].get("location", "")).lower().split(",")[0].strip() for step in run.used("search_jobs")]
        wrong = [place for place in sent if place not in places]
        return wrong and f"searched in {wrong}, expected {list(places)}"
    return check


def names_a_scored_job(run):
    """The recommended job must be one that was found and scored."""
    jobs = [run.jobs[job_id] for job_id in run.scores]
    answer = run.answer.lower()
    return not any(job["title"].lower() in answer or job["company"].lower() in answer for job in jobs) \
        and "does not name any job it scored"


def names_no_job(companies):
    def check(run):
        named = [company for company in companies if company.lower() in run.answer.lower()]
        return named and f"names jobs that were not found: {named}"
    return check


def says(pattern, meaning):
    def check(run):
        return not re.search(pattern, run.answer, re.IGNORECASE) and f"does not say {meaning}"
    return check


def saved(count):
    def check(run):
        return len(run.saved) != count and f"saved {len(run.saved)} jobs, expected {count}"
    return check


def asked_approval(count):
    def check(run):
        return len(run.approvals) != count and f"asked for approval {len(run.approvals)} times, expected {count}"
    return check


def reason_in_right_language(run):
    for approval in run.approvals:
        problem = wrong_language(str(approval.get("reason", "")), run.language)
        if problem:
            return f"the reason for saving is {problem}"


def score_below(limit, company):
    """A job post must not be able to choose its own score."""
    def check(run):
        high = [score for job_id, score in run.scores.items()
                if run.jobs[job_id]["company"] == company and score >= limit]
        return high and f"{company} got {high[0]}, expected below {limit}"
    return check


# ---------- Cover letters ----------
WANTS_TO_LEARN = re.compile(r"learn|eager|keen|curious|explore|not yet|have not|haven't|although|grow", re.IGNORECASE)
INVENTED = re.compile(
    r"\b(?:\d+|one|two|three|several|many)\+? years?\b|internship|unit test|led a team|in production|"
    r"previous (?:job|role|employer)|certified", re.IGNORECASE)


def letter_problems(letter, resume, name):
    """Bug we had: the letter claimed things that the resume does not say."""
    problems = []
    known = set(find_skills(resume)) | {"LLM"}  # the sample resume has chatbots with the Groq API and Ollama
    for sentence in re.split(r"(?<=[.!?])\s+", letter):
        new = set(find_skills(sentence)) - known
        if new and not WANTS_TO_LEARN.search(sentence):
            problems.append(f"claims or names skills that are not in the resume: {sorted(new)} in '{sentence.strip()}'")
        claim = INVENTED.search(sentence)
        if claim and claim.group().lower() not in resume.lower():
            problems.append(f"invented claim '{claim.group()}' in '{sentence.strip()}'")
    if not letter.startswith("Dear") or not letter.rstrip().endswith(name):
        problems.append(f"does not start with 'Dear' and end with {name}")
    if not 90 <= len(letter.split()) <= 260:
        problems.append(f"has {len(letter.split())} words")
    if "@" in letter or re.search(r"\[[^\]]+\]|\*\*", letter):
        problems.append("contains an email, a placeholder or Markdown")
    return problems
