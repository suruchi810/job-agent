"""Accounts and saved jobs, kept in a SQLite database (one file, no server needed).

Safety rules used here:
  - We never store a password. We store a scrypt hash, which cannot be turned back into the password.
  - We never store a login token either, only its hash. A stolen database cannot be used to log in.
  - Every query about saved jobs includes user_id, so a user can only reach their own rows.
  - Values always go in with "?", never by joining strings. This prevents SQL injection.
"""
import hashlib
import hmac
import json
import secrets
import sqlite3
import time
from contextlib import contextmanager
from datetime import date
from pathlib import Path

DB_FILE = Path(__file__).parent / "job_agent.db"
SESSION_SECONDS = 30 * 24 * 60 * 60  # log in again after 30 days
HASH_COST = 2**15                    # higher = slower password guessing
NOT_SCORED = -1                      # in saved_jobs: the user saved the job before it got a score
MAX_SAVED_CHATS = 20                 # per user; the oldest ones are deleted
DAILY_MESSAGES = 10                  # per user, so one person cannot use up the whole Groq limit

TABLES = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY, email TEXT UNIQUE NOT NULL, salt BLOB NOT NULL, password_hash BLOB NOT NULL,
    name TEXT NOT NULL DEFAULT '', locations TEXT NOT NULL DEFAULT '',
    resume_name TEXT NOT NULL DEFAULT '', resume_text TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id), expires_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS saved_jobs (
    user_id INTEGER NOT NULL REFERENCES users(id), id TEXT NOT NULL, title TEXT NOT NULL, location TEXT NOT NULL,
    score INTEGER NOT NULL, reason TEXT NOT NULL, saved_on TEXT NOT NULL,
    company TEXT NOT NULL DEFAULT '', apply_link TEXT NOT NULL DEFAULT '', description TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT '', cover_letter TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (user_id, id)
);
CREATE TABLE IF NOT EXISTS chats (
    id TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id), title TEXT NOT NULL DEFAULT '',
    resume_text TEXT NOT NULL, own_resume INTEGER NOT NULL, state TEXT NOT NULL DEFAULT '', updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS daily_usage (
    user_id INTEGER NOT NULL REFERENCES users(id), day TEXT NOT NULL, messages INTEGER NOT NULL,
    PRIMARY KEY (user_id, day)
);
"""

# Columns added after the first version: (table, column)
NEW_COLUMNS = [("users", "name"), ("users", "locations"), ("users", "resume_name"),
               ("users", "resume_text"), ("saved_jobs", "company"), ("saved_jobs", "apply_link"),
               ("saved_jobs", "description"), ("saved_jobs", "status"), ("saved_jobs", "cover_letter")]


@contextmanager
def connect():
    """Open the database, save the changes if all went well, and always close it."""
    db = sqlite3.connect(DB_FILE, timeout=10)
    db.row_factory = sqlite3.Row  # lets us write row["email"]
    try:
        with db:
            yield db
    finally:
        db.close()


def create_tables():
    with connect() as db:
        db.executescript(TABLES)
        # A database made by an older version misses some columns. Add them without losing any data.
        for table, column in NEW_COLUMNS:
            if column not in {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}:
                db.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT NOT NULL DEFAULT ''")


# ---------- Accounts ----------
def _hash_password(password, salt):
    """Slow on purpose, so guessing millions of passwords takes far too long."""
    return hashlib.scrypt(password.encode(), salt=salt, n=HASH_COST, r=8, p=3, maxmem=2**26)


def _hash_token(token):
    return hashlib.sha256(token.encode()).hexdigest()


def create_user(email, password, name):
    """Returns the new user id, or None if the email is already used."""
    salt = secrets.token_bytes(16)  # random per user: equal passwords get different hashes
    password_hash = _hash_password(password, salt)
    try:
        with connect() as db:
            return db.execute(
                "INSERT INTO users (email, salt, password_hash, name) VALUES (?, ?, ?, ?)",
                (email, salt, password_hash, name),
            ).lastrowid
    except sqlite3.IntegrityError:
        return None


def check_password(email, password):
    """Returns the user id, or None if the email or password is wrong."""
    with connect() as db:
        user = db.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    # Hash even when the email is unknown, so the reply time does not reveal which emails exist.
    password_hash = _hash_password(password, user["salt"] if user else b"no such user")
    if user and hmac.compare_digest(password_hash, user["password_hash"]):
        return user["id"]
    return None


def get_name(user_id):
    with connect() as db:
        return db.execute("SELECT name FROM users WHERE id = ?", (user_id,)).fetchone()["name"]


def get_locations(user_id):
    """The places this user wants jobs from, in order. An empty list means: not chosen yet."""
    with connect() as db:
        text = db.execute("SELECT locations FROM users WHERE id = ?", (user_id,)).fetchone()["locations"]
    return json.loads(text) if text else []


def set_locations(user_id, locations):
    with connect() as db:
        db.execute("UPDATE users SET locations = ? WHERE id = ?", (json.dumps(locations, ensure_ascii=False), user_id))


def create_session(user_id):
    """Log in: returns a random token. The website sends it with every request."""
    token = secrets.token_urlsafe(32)
    with connect() as db:
        db.execute("DELETE FROM sessions WHERE expires_at < ?", (time.time(),))
        db.execute("INSERT INTO sessions VALUES (?, ?, ?)", (_hash_token(token), user_id, time.time() + SESSION_SECONDS))
    return token


def find_user(token):
    """Who does this token belong to? Returns the user id, or None."""
    with connect() as db:
        row = db.execute(
            "SELECT user_id FROM sessions WHERE token_hash = ? AND expires_at > ?", (_hash_token(token), time.time())
        ).fetchone()
    return row["user_id"] if row else None


def delete_session(token):
    with connect() as db:
        db.execute("DELETE FROM sessions WHERE token_hash = ?", (_hash_token(token),))


def use_daily_message(user_id):
    """Count one message. Returns False if the user has none left today."""
    with connect() as db:
        changed = db.execute(
            """INSERT INTO daily_usage VALUES (?, ?, 1)
               ON CONFLICT (user_id, day) DO UPDATE SET messages = messages + 1 WHERE messages < ?""",
            (user_id, date.today().isoformat(), DAILY_MESSAGES),
        ).rowcount
    return changed == 1


# ---------- Resume ----------
def get_resume(user_id):
    """The saved resume as {"name", "text"}, or None. We keep only its text, not the PDF file."""
    with connect() as db:
        row = db.execute("SELECT resume_name, resume_text FROM users WHERE id = ?", (user_id,)).fetchone()
    return {"name": row["resume_name"], "text": row["resume_text"]} if row["resume_text"] else None


def set_resume(user_id, name, text):
    with connect() as db:
        db.execute("UPDATE users SET resume_name = ?, resume_text = ? WHERE id = ?", (name, text, user_id))


def delete_resume(user_id):
    """Delete the resume, and the chats and cover letters made from it, because they contain its details."""
    with connect() as db:
        db.execute("UPDATE users SET resume_name = '', resume_text = '' WHERE id = ?", (user_id,))
        db.execute("DELETE FROM chats WHERE user_id = ? AND own_resume = 1", (user_id,))
        db.execute("UPDATE saved_jobs SET cover_letter = '' WHERE user_id = ?", (user_id,))


# ---------- Chats ----------
def add_chat(chat_id, user_id, resume_text, own_resume):
    with connect() as db:
        db.execute(
            "INSERT INTO chats (id, user_id, resume_text, own_resume, updated_at) VALUES (?, ?, ?, ?, ?)",
            (chat_id, user_id, resume_text, own_resume, time.time()),
        )
        db.execute(
            """DELETE FROM chats WHERE user_id = ? AND id NOT IN
               (SELECT id FROM chats WHERE user_id = ? ORDER BY updated_at DESC, rowid DESC LIMIT ?)""",
            (user_id, user_id, MAX_SAVED_CHATS),
        )


def save_chat(chat_id, title, state):
    """Only updates. So a chat the user deleted while the agent was working does not come back."""
    with connect() as db:
        db.execute(
            "UPDATE chats SET title = ?, state = ?, updated_at = ? WHERE id = ?",
            (title, json.dumps(state, ensure_ascii=False), time.time(), chat_id),
        )


def get_chat(chat_id, user_id):
    """Returns {"resume_text", "state"}, or None if this user has no such chat."""
    with connect() as db:
        row = db.execute(
            "SELECT resume_text, state FROM chats WHERE id = ? AND user_id = ?", (chat_id, user_id)
        ).fetchone()
    return {"resume_text": row["resume_text"], "state": json.loads(row["state"] or "null")} if row else None


def list_chats(user_id):
    """Chats with at least one message, newest first."""
    with connect() as db:
        rows = db.execute(
            "SELECT id, title FROM chats WHERE user_id = ? AND title != '' ORDER BY updated_at DESC", (user_id,)
        ).fetchall()
    return [dict(row) for row in rows]


def delete_chat(chat_id, user_id):
    with connect() as db:
        db.execute("DELETE FROM chats WHERE id = ? AND user_id = ?", (chat_id, user_id))


# ---------- Saved jobs ----------
class UserJobs:
    """One user's saved jobs. It has the same load() and add() as FileJobs in tools.py."""

    def __init__(self, user_id):
        self.user_id = user_id

    def load(self):
        with connect() as db:
            rows = db.execute(
                """SELECT id, title, company, location, apply_link, score, reason, saved_on, cover_letter,
                   CASE status WHEN '' THEN 'Saved' ELSE status END AS status
                   FROM saved_jobs WHERE user_id = ? ORDER BY rowid""",
                (self.user_id,),
            ).fetchall()
        return [{**dict(row), "score": None if row["score"] == NOT_SCORED else row["score"]} for row in rows]

    def add(self, job):
        """Returns False if this user already saved the job."""
        with connect() as db:
            added = db.execute(
                """INSERT OR IGNORE INTO saved_jobs
                   (user_id, id, title, company, location, apply_link, score, reason, saved_on, description)
                   VALUES (:user_id, :id, :title, :company, :location, :apply_link, :score, :reason, :saved_on,
                           :description)""",
                {"user_id": self.user_id, **job, "score": NOT_SCORED if job["score"] is None else job["score"]},
            ).rowcount
        return added == 1

    def get(self, job_id):
        """One job with its description, for the cover letter. None if this user has not saved it."""
        with connect() as db:
            row = db.execute(
                "SELECT title, company, location, description FROM saved_jobs WHERE user_id = ? AND id = ?",
                (self.user_id, job_id),
            ).fetchone()
        return dict(row) if row else None

    def set_status(self, job_id, status):
        self._update("status", job_id, status)

    def set_cover_letter(self, job_id, text):
        self._update("cover_letter", job_id, text)

    def _update(self, column, job_id, value):  # column is always one of our own two names, never user input
        with connect() as db:
            db.execute(f"UPDATE saved_jobs SET {column} = ? WHERE user_id = ? AND id = ?", (value, self.user_id, job_id))

    def remove(self, job_id):
        with connect() as db:
            db.execute("DELETE FROM saved_jobs WHERE user_id = ? AND id = ?", (self.user_id, job_id))
