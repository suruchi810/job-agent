"""Accounts and saved jobs, kept in a SQLite database (one file, no server needed).

Safety rules used here:
  - We never store a password. We store a scrypt hash, which cannot be turned back into the password.
  - We never store a login token either, only its hash. A stolen database cannot be used to log in.
  - Every query about saved jobs includes user_id, so a user can only reach their own rows.
  - Values always go in with "?", never by joining strings. This prevents SQL injection.
"""
import hashlib
import hmac
import secrets
import sqlite3
import time
from contextlib import contextmanager
from datetime import date
from pathlib import Path

DB_FILE = Path(__file__).parent / "job_agent.db"
SESSION_SECONDS = 30 * 24 * 60 * 60  # log in again after 30 days
HASH_COST = 2**15                    # higher = slower password guessing
DAILY_MESSAGES = 10                  # per user, so one person cannot use up the whole Groq limit

TABLES = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY, email TEXT UNIQUE NOT NULL, salt BLOB NOT NULL, password_hash BLOB NOT NULL,
    name TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id), expires_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS saved_jobs (
    user_id INTEGER NOT NULL REFERENCES users(id), id TEXT NOT NULL, title TEXT NOT NULL, location TEXT NOT NULL,
    score INTEGER NOT NULL, reason TEXT NOT NULL, saved_on TEXT NOT NULL,
    PRIMARY KEY (user_id, id)
);
CREATE TABLE IF NOT EXISTS daily_usage (
    user_id INTEGER NOT NULL REFERENCES users(id), day TEXT NOT NULL, messages INTEGER NOT NULL,
    PRIMARY KEY (user_id, day)
);
"""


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
        # A database made by an older version has no name column. Add it without losing any data.
        if "name" not in {row["name"] for row in db.execute("PRAGMA table_info(users)")}:
            db.execute("ALTER TABLE users ADD COLUMN name TEXT NOT NULL DEFAULT ''")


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


# ---------- Saved jobs ----------
class UserJobs:
    """One user's saved jobs. It has the same load() and add() as FileJobs in tools.py."""

    def __init__(self, user_id):
        self.user_id = user_id

    def load(self):
        with connect() as db:
            rows = db.execute(
                "SELECT id, title, location, score, reason, saved_on FROM saved_jobs WHERE user_id = ? ORDER BY rowid",
                (self.user_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def add(self, job):
        """Returns False if this user already saved the job."""
        with connect() as db:
            added = db.execute(
                """INSERT OR IGNORE INTO saved_jobs (user_id, id, title, location, score, reason, saved_on)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (self.user_id, job["id"], job["title"], job["location"], job["score"], job["reason"], job["saved_on"]),
            ).rowcount
        return added == 1
