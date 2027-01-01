"""The backend for the mobile app. It puts the same agent behind web addresses (an API).

Run:  python -m uvicorn api:app --port 8000     Try it:  http://localhost:8000/docs

The agent can need a minute, which is too long for one phone request. So:
  1. the app sends a message and gets a reply at once (status "working")
  2. the agent works in a background thread
  3. the app asks GET /chats/{id} every second or so, and shows the new steps

Status is one of: ready, working, waiting_approval, failed.

Login: /signup and /login return a token. Every other request must send it in a header:
  Authorization: Bearer <token>
"""
import re
import threading
import time
import tomllib
import unicodedata
import uuid
from io import BytesIO
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, UploadFile
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from openai import BadRequestError, OpenAIError, RateLimitError
from pydantic import BaseModel, Field

import database
from agent import JobAgent
from analyzer import extract_text_from_pdf
from cover_letter import write_cover_letter
from job_search import JobSearch
from models import MODELS, DailyLimitError
from tools import DEFAULT_PLACES, TOOL_SCHEMAS, ToolError, Toolbox
from voice import transcribe

FOLDER = Path(__file__).parent
SAMPLE_RESUME = FOLDER / "sample" / "sample_resume.pdf"
MODEL = MODELS[0]
MAX_PDF_BYTES = 5 * 1024 * 1024
MAX_RESUME_CHARS = 15000
MAX_OPEN_CHATS = 3  # per user, kept in memory; the others are read from the database when needed
MAX_WRONG_LOGINS = 5
LOGIN_WAIT_SECONDS = 5 * 60
MAX_LOCATIONS = 5  # each place can use one of the 200 free job searches a month
MAX_AUDIO_BYTES = 5 * 1024 * 1024  # the app stops after one minute, which is about 1 MB
AUDIO_TYPES = {".m4a", ".mp4", ".webm", ".ogg", ".wav"}
RECORDINGS_PER_HOUR = 40  # per user, because all users share one free Whisper limit

database.create_tables()
app = FastAPI(title="Job Agent API")
chats = {}         # chat id -> Chat, only the open ones
open_lock = threading.Lock()
wrong_logins = {}  # email -> times of recent wrong logins
recordings = {}    # user id -> times of recent voice recordings


class Account(BaseModel):
    email: str = Field(max_length=200)
    password: str = Field(max_length=128)


class NewAccount(Account):
    name: str = Field(max_length=80)


class Locations(BaseModel):
    locations: list[str] = Field(max_length=20)


class JobChange(BaseModel):
    """What the user may change in a saved job. A missing field stays as it is."""
    status: Literal["Saved", "Applied", "Interview", "Offer", "Rejected"] | None = None
    cover_letter: str | None = Field(default=None, min_length=1, max_length=5000)


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class Approval(BaseModel):
    approved: bool


class Chat:
    """One conversation: an agent, its steps so far, and what it is doing now."""

    def __init__(self, chat_id, user_id, agent):
        self.id = chat_id
        self.user_id = user_id
        self.agent = agent
        self.status = "ready"
        self.steps = []
        self.approval = None
        self.error = None  # a message the user can read, when the status is "failed"
        self.lock = threading.Lock()  # two quick taps must not start the agent twice

    def start(self, needed_status, prepare):
        """Check the status, prepare the agent, and run it in the background."""
        with self.lock:
            if self.status != needed_status:
                raise HTTPException(409, f"Not possible now. The chat status is '{self.status}'.")
            prepare()
            self.approval = None
            self.error = None
            self.status = "working"
            self._save("working")
        threading.Thread(target=self._work, daemon=True).start()

    def _work(self):
        next_status = "ready"
        try:
            for step in self.agent.run():
                if step["type"] == "approval":
                    self.approval = step
                    next_status = "waiting_approval"
                else:
                    self.steps.append(step)
                    self._save("working")
        except DailyLimitError as error:
            self.error = str(error)
            next_status = "failed"
        except Exception as error:
            print(f"Agent error: {error}")  # details stay on the server
            self.error = "Something went wrong. Wait a few seconds, then continue from the same step."
            next_status = "failed"
        try:
            self._save(next_status)
        finally:
            self.status = next_status  # last, so nobody can start the agent again before we have saved

    def _save(self, status):
        """Write the chat to the database, so it survives a refresh, a new login and a server restart."""
        title = next((step["text"][:80] for step in self.steps if step["type"] == "user"), "")
        database.save_chat(self.id, title, {
            "status": status, "steps": self.steps, "approval": self.approval, "error": self.error,
            "agent": self.agent.state(),
        })

    def load(self, state):
        self.steps, self.approval, self.error = state["steps"], state["approval"], state["error"]
        self.status = state["status"]
        self.agent.load_state(state["agent"])
        if self.status == "working":  # the server stopped in the middle of the work
            self.status = "failed"
            self.error = "The server restarted while the agent was working."

    def view(self):
        return {"status": self.status, "steps": list(self.steps), "approval": self.approval, "error": self.error}


# ---------- Accounts ----------
def read_token(header: HTTPAuthorizationCredentials | None = Depends(HTTPBearer(auto_error=False))):
    return header.credentials if header else ""


def current_user(token: str = Depends(read_token)):
    """FastAPI runs this before each protected request. No valid token means no entry."""
    user_id = database.find_user(token)
    if user_id is None:
        raise HTTPException(401, "Please log in.")
    return user_id


def clean_email(email):
    email = email.strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s.]+(\.[^@\s.]+)*\.[^@\s.]{2,}", email):
        raise HTTPException(400, "Enter a valid email address.")
    return email


def clean_name(name):
    name = " ".join(name.split())
    # Unicode groups: L = letters, M = vowel signs. So names in Hindi and other languages work too.
    groups = [unicodedata.category(char)[0] for char in name]
    if not name:
        raise HTTPException(400, "Enter your full name.")
    if not all(group in "LM" or char in " .'’-" for char, group in zip(name, groups)):
        raise HTTPException(400, "Use only letters in your name, no numbers or symbols.")
    if groups.count("L") < 2:
        raise HTTPException(400, "The name needs at least 2 letters.")
    return name


def check_new_password(password):
    if len(password) < 8:
        raise HTTPException(400, "The password needs at least 8 characters.")
    if not any(char.isalpha() for char in password) or not re.search("[0-9]", password):
        raise HTTPException(400, "Use at least one letter and one number in the password.")


@app.post("/signup", status_code=201)
def sign_up(account: NewAccount):
    email = clean_email(account.email)
    name = clean_name(account.name)
    check_new_password(account.password)
    user_id = database.create_user(email, account.password, name)
    if user_id is None:
        raise HTTPException(409, "This email already has an account. Log in instead.")
    return {"token": database.create_session(user_id), "email": email, "name": name}


@app.post("/login")
def log_in(account: Account):
    email = clean_email(account.email)
    recent = [t for t in wrong_logins.get(email, []) if t > time.time() - LOGIN_WAIT_SECONDS]
    if len(recent) >= MAX_WRONG_LOGINS:  # stops someone from guessing password after password
        raise HTTPException(429, "Too many wrong passwords. Try again in 5 minutes.")
    user_id = database.check_password(email, account.password)
    if user_id is None:
        wrong_logins[email] = [*recent, time.time()]
        raise HTTPException(400, "Wrong email or password.")
    wrong_logins.pop(email, None)
    name = database.get_name(user_id)
    return {"token": database.create_session(user_id), "email": email, "name": name}


@app.post("/logout")
def log_out(token: str = Depends(read_token)):
    database.delete_session(token)
    return {"status": "logged out"}


# ---------- Chats ----------
def read_secrets():
    return tomllib.loads((FOLDER / ".streamlit" / "secrets.toml").read_text(encoding="utf-8"))


def count_message(user_id):
    """Everything that uses the AI counts, so one person cannot use up the whole Groq limit."""
    if not database.use_daily_message(user_id):
        raise HTTPException(429, f"You have used your {database.DAILY_MESSAGES} messages for today. Come back tomorrow.")


def get_places(user_id):
    return database.get_locations(user_id) or DEFAULT_PLACES


def make_agent(resume_text, user_id):
    secrets = read_secrets()
    api_key = secrets["GROQ_API_KEY"]
    job_search = JobSearch(secrets.get("JSEARCH_API_KEY"))
    toolbox = Toolbox(resume_text, api_key, MODEL, job_search, database.UserJobs(user_id), lambda: get_places(user_id))
    return JobAgent(toolbox, TOOL_SCHEMAS, api_key, MODEL)


def get_chat(chat_id: str, user_id: int = Depends(current_user)):
    """Find a chat, but only if it belongs to this user. Others get "not found", so they learn nothing."""
    with open_lock:  # two requests at once must not open the same chat twice
        chat = chats.get(chat_id)
        if chat is None:
            saved = database.get_chat(chat_id, user_id)
            if saved:
                chat = open_chat(chat_id, user_id, saved["resume_text"])
                if saved["state"]:
                    chat.load(saved["state"])
    if chat is None or chat.user_id != user_id:
        raise HTTPException(404, "Chat not found. Start a new one.")
    return chat


def open_chat(chat_id, user_id, resume_text):
    """Put a chat in memory. The user's oldest open chats leave the memory, but stay in the database."""
    chats[chat_id] = Chat(chat_id, user_id, make_agent(resume_text, user_id))
    own = [key for key, chat in list(chats.items()) if chat.user_id == user_id]
    for old_id in own[:-MAX_OPEN_CHATS]:
        if chats[old_id].status != "working":
            chats.pop(old_id, None)
    return chats[chat_id]


@app.get("/chats")
def list_chats(user_id: int = Depends(current_user)):
    return database.list_chats(user_id)


@app.post("/chats", status_code=201)
def create_chat(user_id: int = Depends(current_user)):
    """Start a chat with the user's saved resume, or with the sample resume if there is none."""
    resume = database.get_resume(user_id)
    text = resume["text"] if resume else extract_text_from_pdf(SAMPLE_RESUME)
    chat_id = uuid.uuid4().hex
    database.add_chat(chat_id, user_id, text, own_resume=resume is not None)
    with open_lock:
        open_chat(chat_id, user_id, text)
    return {"chat_id": chat_id}


@app.delete("/chats/{chat_id}")
def delete_chat(chat_id: str, user_id: int = Depends(current_user)):
    database.delete_chat(chat_id, user_id)
    forget_deleted_chats(user_id)
    return {"status": "deleted"}


def forget_deleted_chats(user_id):
    """Remove from memory the chats that are no longer in the database."""
    with open_lock:
        for key, chat in list(chats.items()):
            if chat.user_id == user_id and database.get_chat(key, user_id) is None:
                chats.pop(key)


@app.get("/chats/{chat_id}")
def read_chat(chat: Chat = Depends(get_chat)):
    """The app calls this again and again to show live progress."""
    return chat.view()


@app.post("/chats/{chat_id}/messages", status_code=202)
def send_message(message: Message, chat: Chat = Depends(get_chat)):
    def prepare():
        count_message(chat.user_id)
        chat.agent.ask(message.text)
        chat.steps.append({"type": "user", "text": message.text})

    chat.start("ready", prepare)
    return chat.view()


@app.post("/chats/{chat_id}/approval", status_code=202)
def answer_approval(answer: Approval, chat: Chat = Depends(get_chat)):
    """The user's Yes or No for the tool that is waiting."""
    chat.start("waiting_approval", lambda: chat.agent.decide(answer.approved))
    return chat.view()


@app.post("/chats/{chat_id}/retry", status_code=202)
def retry(chat: Chat = Depends(get_chat)):
    """Continue after an error, for example when the internet was down."""
    chat.start("failed", lambda: None)
    return chat.view()


# ---------- Voice ----------
@app.post("/transcribe")
def transcribe_voice(audio: UploadFile, user_id: int = Depends(current_user)):
    """Voice typing: a recording in, its text out. Nothing is saved, and the agent does not see it yet."""
    file_type = Path(audio.filename or "").suffix.lower()
    data = audio.file.read(MAX_AUDIO_BYTES + 1)
    if file_type not in AUDIO_TYPES or not data:
        raise HTTPException(400, "Could not read that recording.")
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "The recording is too long.")
    recent = [t for t in recordings.get(user_id, []) if t > time.time() - 60 * 60]
    if len(recent) >= RECORDINGS_PER_HOUR:
        raise HTTPException(429, "Too many recordings. Please type, or try again later.")
    recordings[user_id] = [*recent, time.time()]
    try:
        text = transcribe(data, f"voice{file_type}", read_secrets()["GROQ_API_KEY"])
    except RateLimitError:
        raise HTTPException(503, "Voice typing is busy now. Please type, or try again later.")
    except BadRequestError as error:
        print(f"Voice error: {error}")  # details stay on the server
        raise HTTPException(400, "Could not read that recording. Please speak a little longer.")
    except OpenAIError as error:
        print(f"Voice error: {error}")
        raise HTTPException(502, "Voice typing did not work this time. Please try again.")
    if not text:
        raise HTTPException(400, "I could not hear anything. Please try again.")
    return {"text": text}


@app.get("/saved-jobs")
def saved_jobs(user_id: int = Depends(current_user)):
    return database.UserJobs(user_id).load()


@app.post("/chats/{chat_id}/jobs/{job_id}/save", status_code=201)
def save_job(job_id: str, chat: Chat = Depends(get_chat)):
    """The Save button. Only a job that was found in this chat can be saved."""
    try:
        chat.agent.toolbox.save_by_user(job_id)
    except ToolError:
        raise HTTPException(404, "Job not found in this chat.")
    return database.UserJobs(chat.user_id).load()


@app.patch("/saved-jobs/{job_id:path}")  # :path, because a job id may contain "/"
def change_saved_job(job_id: str, change: JobChange, user_id: int = Depends(current_user)):
    jobs = database.UserJobs(user_id)
    if change.status:
        jobs.set_status(job_id, change.status)
    if change.cover_letter:
        jobs.set_cover_letter(job_id, change.cover_letter)
    return jobs.load()


@app.post("/saved-jobs/{job_id:path}/cover-letter")
def create_cover_letter(job_id: str, user_id: int = Depends(current_user)):
    """Write a letter with AI and save it with the job."""
    jobs = database.UserJobs(user_id)
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "This job is not in your saved jobs.")
    resume = database.get_resume(user_id)
    if resume is None:  # a letter about the made-up person in the sample would be misleading
        raise HTTPException(400, "Upload your own resume first. The letter is written from it.")
    count_message(user_id)
    try:
        letter = write_cover_letter(resume["text"], job, read_secrets()["GROQ_API_KEY"], MODEL)
    except DailyLimitError as error:
        raise HTTPException(503, str(error))
    except (OpenAIError, ValueError) as error:
        print(f"Cover letter error: {error}")  # details stay on the server
        raise HTTPException(502, "The AI could not write the letter this time. Please try again.")
    jobs.set_cover_letter(job_id, letter)
    return jobs.load()


@app.delete("/saved-jobs/{job_id:path}")
def remove_saved_job(job_id: str, user_id: int = Depends(current_user)):
    database.UserJobs(user_id).remove(job_id)
    return database.UserJobs(user_id).load()


# ---------- Locations ----------
@app.get("/locations")
def read_locations(user_id: int = Depends(current_user)):
    return get_places(user_id)


@app.put("/locations")
def save_locations(new: Locations, user_id: int = Depends(current_user)):
    """Replace the user's list. The order matters: the agent searches from first to last."""
    places = {}  # lowercase name -> name, so "raipur" and "Raipur" count as one
    for text in new.locations:
        place = " ".join(text.split())
        # Only letters, because this text goes to the job search and to the LLM.
        if not 2 <= len(place) <= 40 or not all(char.isascii() and char.isalpha() or char in " .'-" for char in place):
            raise HTTPException(400, "Write the place in English letters, like Raipur.")
        places.setdefault(place.lower(), place)
    if not 1 <= len(places) <= MAX_LOCATIONS:
        raise HTTPException(400, f"Choose 1 to {MAX_LOCATIONS} locations.")
    database.set_locations(user_id, list(places.values()))
    return get_places(user_id)


# ---------- Resume ----------
@app.get("/resume")
def read_resume(user_id: int = Depends(current_user)):
    """Only the file name. The website does not need the text."""
    resume = database.get_resume(user_id)
    return {"name": resume["name"] if resume else None}


@app.post("/resume", status_code=201)
def save_resume(resume: UploadFile, user_id: int = Depends(current_user)):
    """Save the text of a resume PDF. New chats use it."""
    data = resume.file.read(MAX_PDF_BYTES + 1)
    if len(data) > MAX_PDF_BYTES:
        raise HTTPException(413, "The PDF is larger than 5 MB.")
    try:
        text = extract_text_from_pdf(BytesIO(data))
    except Exception:
        raise HTTPException(400, "Could not read that PDF.")
    if not text:
        raise HTTPException(400, "No text found in the PDF. It may be a scanned image.")
    name = (resume.filename or "resume.pdf")[-100:]
    database.set_resume(user_id, name, text[:MAX_RESUME_CHARS])
    return {"name": name}


@app.delete("/resume")
def delete_resume(user_id: int = Depends(current_user)):
    database.delete_resume(user_id)
    forget_deleted_chats(user_id)
    return {"name": None}
