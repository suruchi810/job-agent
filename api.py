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

from fastapi import Depends, FastAPI, HTTPException, UploadFile
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

import database
from agent import JobAgent
from analyzer import extract_text_from_pdf
from models import MODELS, DailyLimitError
from tools import TOOL_SCHEMAS, Toolbox

FOLDER = Path(__file__).parent
SAMPLE_RESUME = FOLDER / "sample" / "sample_resume.pdf"
MODEL = MODELS[0]
MAX_PDF_BYTES = 5 * 1024 * 1024
MAX_CHATS_PER_USER = 3  # chats live in memory, so a user's oldest one is dropped after this
MAX_WRONG_LOGINS = 5
LOGIN_WAIT_SECONDS = 5 * 60

database.create_tables()
app = FastAPI(title="Job Agent API")
chats = {}         # chat id -> Chat
wrong_logins = {}  # email -> times of recent wrong logins


class Account(BaseModel):
    email: str = Field(max_length=200)
    password: str = Field(max_length=128)


class NewAccount(Account):
    name: str = Field(max_length=80)


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class Approval(BaseModel):
    approved: bool


class Chat:
    """One conversation: an agent, its steps so far, and what it is doing now."""

    def __init__(self, user_id, agent):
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
        except DailyLimitError as error:
            self.error = str(error)
            next_status = "failed"
        except Exception as error:
            print(f"Agent error: {error}")  # details stay on the server
            self.error = "Something went wrong. Wait a few seconds, then continue from the same step."
            next_status = "failed"
        self.status = next_status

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
def make_agent(resume_text, user_id):
    secrets = tomllib.loads((FOLDER / ".streamlit" / "secrets.toml").read_text(encoding="utf-8"))
    api_key = secrets["GROQ_API_KEY"]
    return JobAgent(Toolbox(resume_text, api_key, MODEL, database.UserJobs(user_id)), TOOL_SCHEMAS, api_key, MODEL)


def get_chat(chat_id: str, user_id: int = Depends(current_user)):
    """Find a chat, but only if it belongs to this user. Others get "not found", so they learn nothing."""
    chat = chats.get(chat_id)
    if chat is None or chat.user_id != user_id:
        raise HTTPException(404, "Chat not found. Start a new one.")
    return chat


@app.post("/chats", status_code=201)
def create_chat(resume: UploadFile | None = None, user_id: int = Depends(current_user)):
    """Start a chat. Send a resume PDF, or nothing to use the sample resume."""
    source = SAMPLE_RESUME
    if resume:
        data = resume.file.read(MAX_PDF_BYTES + 1)
        if len(data) > MAX_PDF_BYTES:
            raise HTTPException(413, "The PDF is larger than 5 MB.")
        source = BytesIO(data)
    try:
        text = extract_text_from_pdf(source)
    except Exception:
        raise HTTPException(400, "Could not read that PDF.")
    if not text:
        raise HTTPException(400, "No text found in the PDF. It may be a scanned image.")

    chat_id = uuid.uuid4().hex
    chats[chat_id] = Chat(user_id, make_agent(text, user_id))
    own_chats = [key for key, chat in list(chats.items()) if chat.user_id == user_id]
    for old_id in own_chats[:-MAX_CHATS_PER_USER]:
        chats.pop(old_id, None)
    return {"chat_id": chat_id}


@app.get("/chats/{chat_id}")
def read_chat(chat: Chat = Depends(get_chat)):
    """The app calls this again and again to show live progress."""
    return chat.view()


@app.post("/chats/{chat_id}/messages", status_code=202)
def send_message(message: Message, chat: Chat = Depends(get_chat)):
    def prepare():
        if not database.use_daily_message(chat.user_id):
            raise HTTPException(429, f"You have used your {database.DAILY_MESSAGES} messages for today. Come back tomorrow.")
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


@app.get("/saved-jobs")
def saved_jobs(user_id: int = Depends(current_user)):
    return database.UserJobs(user_id).load()
