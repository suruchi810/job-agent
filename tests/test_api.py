"""API tests with a fake agent: free, no internet."""
import threading
import time

import pytest
from fastapi.testclient import TestClient

import api
import database


class FakeAgent:
    """Each run() plays the next script: a list of steps, an error, or an Event to wait for."""

    def __init__(self, *scripts):
        self.scripts, self.asked, self.decisions = list(scripts), [], []

    def ask(self, text):
        self.asked.append(text)

    def decide(self, approved):
        self.decisions.append(approved)

    def run(self):
        for item in self.scripts.pop(0):
            if isinstance(item, Exception):
                raise item
            if isinstance(item, threading.Event):
                item.wait(5)
            else:
                yield item


ANSWER = {"type": "answer", "text": "done"}
APPROVAL = {"type": "approval", "name": "save_job", "input": {"job_id": "J2"}}


@pytest.fixture(autouse=True)
def fresh(monkeypatch, tmp_path):
    """Every test gets its own empty database, never the real one."""
    monkeypatch.setattr(database, "DB_FILE", tmp_path / "test.db")
    monkeypatch.setattr(database, "HASH_COST", 2)  # fast, for tests only
    database.create_tables()
    api.chats.clear()
    api.wrong_logins.clear()


def new_user(email):
    client = TestClient(api.app)
    reply = client.post("/signup", json={"email": email, "password": "long-password1", "name": "Priya Sharma"})
    client.headers["Authorization"] = f"Bearer {reply.json()['token']}"
    return client


@pytest.fixture
def client():
    return new_user("priya@example.com")


def start(client, monkeypatch, *scripts):
    agent = FakeAgent(*scripts)
    monkeypatch.setattr(api, "make_agent", lambda text, user_id: agent)
    return agent, f"/chats/{client.post('/chats').json()['chat_id']}"


def wait(client, url):
    for _ in range(200):
        chat = client.get(url).json()
        if chat["status"] != "working":
            return chat
        time.sleep(0.01)
    raise AssertionError("still working")


def test_message_and_answer(client, monkeypatch):
    agent, url = start(client, monkeypatch, [ANSWER])
    assert client.post(f"{url}/messages", json={"text": "hi"}).status_code == 202
    chat = wait(client, url)
    assert chat["status"] == "ready" and agent.asked == ["hi"]
    assert chat["steps"] == [{"type": "user", "text": "hi"}, ANSWER]


@pytest.mark.parametrize("approved", [True, False])
def test_approval(client, monkeypatch, approved):
    agent, url = start(client, monkeypatch, [APPROVAL], [ANSWER])
    client.post(f"{url}/messages", json={"text": "save"})
    chat = wait(client, url)
    assert chat["status"] == "waiting_approval" and chat["approval"] == APPROVAL
    assert client.post(f"{url}/messages", json={"text": "more"}).status_code == 409
    client.post(f"{url}/approval", json={"approved": approved})
    chat = wait(client, url)
    assert agent.decisions == [approved] and chat["approval"] is None and chat["status"] == "ready"


def test_second_message_is_refused_while_working(client, monkeypatch):
    gate = threading.Event()
    agent, url = start(client, monkeypatch, [gate, ANSWER])
    client.post(f"{url}/messages", json={"text": "one"})
    assert client.post(f"{url}/messages", json={"text": "two"}).status_code == 409
    gate.set()
    wait(client, url)
    assert agent.asked == ["one"]


def test_error_then_retry(client, monkeypatch):
    _, url = start(client, monkeypatch, [RuntimeError("secret detail")], [ANSWER])
    client.post(f"{url}/messages", json={"text": "hi"})
    chat = wait(client, url)
    assert chat["status"] == "failed" and "secret detail" not in str(chat)
    client.post(f"{url}/retry")
    assert wait(client, url)["status"] == "ready"


def test_bad_requests(client, monkeypatch):
    _, url = start(client, monkeypatch)
    assert client.get("/chats/nope").status_code == 404
    assert client.post(f"{url}/messages", json={"text": ""}).status_code == 422
    assert client.post(f"{url}/approval", json={"approved": True}).status_code == 409
    assert client.post("/chats", files={"resume": ("a.pdf", b"not a pdf")}).status_code == 400
    assert client.post("/chats", files={"resume": ("a.pdf", b"x" * (api.MAX_PDF_BYTES + 1))}).status_code == 413


def test_pdf_upload_reaches_the_agent(client, monkeypatch):
    seen = []
    monkeypatch.setattr(api, "make_agent", lambda text, user_id: seen.append(text) or FakeAgent())
    with open(api.SAMPLE_RESUME, "rb") as pdf:
        assert client.post("/chats", files={"resume": ("cv.pdf", pdf)}).status_code == 201
    assert "Python" in seen[0]


def test_daily_limit_is_explained(client, monkeypatch):
    _, url = start(client, monkeypatch, [api.DailyLimitError("limit finished")])
    client.post(f"{url}/messages", json={"text": "hi"})
    chat = wait(client, url)
    assert chat["status"] == "failed" and chat["error"] == "limit finished"


# ---------- Accounts ----------
JOB = {"id": "J2", "title": "AI Developer", "location": "Bhilai", "score": 80, "reason": "fits", "saved_on": "2027-01-01"}


def test_everything_needs_a_login(client, monkeypatch):
    _, url = start(client, monkeypatch)
    for headers in ({}, {"Authorization": "Bearer wrong"}):
        visitor = TestClient(api.app, headers=headers)
        for method, path in [
            ("GET", "/saved-jobs"), ("POST", "/chats"), ("GET", url), ("POST", f"{url}/messages"),
            ("POST", f"{url}/approval"), ("POST", f"{url}/retry"),
        ]:
            assert visitor.request(method, path, json={"text": "hi", "approved": True}).status_code == 401, path


def test_each_user_sees_only_their_own_jobs(client):
    rahul = new_user("rahul@example.com")
    priya_jobs = database.UserJobs(database.check_password("priya@example.com", "long-password1"))
    assert priya_jobs.add(JOB) and not priya_jobs.add(JOB)
    assert client.get("/saved-jobs").json() == [JOB]
    assert rahul.get("/saved-jobs").json() == []
    rahul_jobs = database.UserJobs(database.check_password("rahul@example.com", "long-password1"))
    assert rahul_jobs.add(JOB)  # both users may save the same job


def test_other_users_cannot_open_my_chat(client, monkeypatch):
    agent, url = start(client, monkeypatch, [APPROVAL])
    client.post(f"{url}/messages", json={"text": "save"})
    wait(client, url)
    rahul = new_user("rahul@example.com")
    assert rahul.get(url).status_code == 404
    assert rahul.post(f"{url}/approval", json={"approved": True}).status_code == 404
    assert rahul.post(f"{url}/messages", json={"text": "hi"}).status_code == 404
    assert agent.decisions == []


def test_agent_saves_for_the_right_user(client):
    user_id = database.check_password("priya@example.com", "long-password1")
    assert api.make_agent("resume", user_id).toolbox.saved_jobs.user_id == user_id


def test_login_and_logout(client):
    visitor = TestClient(api.app)
    login = lambda email, password: visitor.post("/login", json={"email": email, "password": password})
    assert login("priya@example.com", "wrong-password").status_code == 400
    assert login("nobody@example.com", "long-password1").json() == login("priya@example.com", "bad").json()
    token = login(" PRIYA@example.com ", "long-password1").json()["token"]
    headers = {"Authorization": f"Bearer {token}"}
    assert visitor.get("/saved-jobs", headers=headers).status_code == 200
    visitor.post("/logout", headers=headers)
    assert visitor.get("/saved-jobs", headers=headers).status_code == 401
    assert client.get("/saved-jobs").status_code == 200  # the other session still works


def test_bad_signups(client):
    def sign_up(email, password, name="Priya Sharma"):
        return client.post("/signup", json={"email": email, "password": password, "name": name}).status_code

    assert sign_up("priya@example.com", "long-password1") == 409
    assert sign_up("not-an-email", "long-password1") == 400
    assert sign_up("new@example.com", "short") == 400
    for password in ("only-letters", "1234567890"):
        assert sign_up("new@example.com", password) == 400, password
    for email in ("a@b", "a@b.c", "a@.com", "a@b..com", "a b@example.com", "a@@example.com", ""):
        assert sign_up(email, "long-password1") == 400, email
    for name in ("   ", "A", "Priya123", "<b>Priya</b>", "..", "😀😀"):
        assert sign_up("new@example.com", "long-password1", name) == 400, name
    assert client.post("/signup", json={"email": "new@example.com", "password": "long-password1"}).status_code == 422
    assert sign_up("new@example.com", "long-password1") == 201


def test_names_from_other_languages_are_allowed(client):
    for number, name in enumerate(("प्रिया शर्मा", "José O'Neil", "Anne-Marie", "S. Kumar")):
        account = {"email": f"user{number}@mail.example.co.in", "password": "long-password1", "name": name}
        assert client.post("/signup", json=account).json()["name"] == name


def test_login_returns_the_name(client):
    reply = client.post("/login", json={"email": "priya@example.com", "password": "long-password1"})
    assert reply.json()["name"] == "Priya Sharma"


def test_old_database_gets_the_name_column(monkeypatch, tmp_path):
    monkeypatch.setattr(database, "DB_FILE", tmp_path / "old.db")
    with database.connect() as db:
        db.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT UNIQUE NOT NULL, "
                   "salt BLOB NOT NULL, password_hash BLOB NOT NULL)")
        db.execute("INSERT INTO users VALUES (1, 'old@example.com', x'00', x'00')")
    database.create_tables()
    database.create_tables()  # a second start must not fail
    assert database.get_name(1) == ""


def test_password_guessing_is_stopped(client):
    for _ in range(api.MAX_WRONG_LOGINS):
        client.post("/login", json={"email": "priya@example.com", "password": "guess"})
    assert client.post("/login", json={"email": "priya@example.com", "password": "long-password1"}).status_code == 429


def test_session_expires(client, monkeypatch):
    now = time.time()
    monkeypatch.setattr(database.time, "time", lambda: now + database.SESSION_SECONDS + 1)
    assert client.get("/saved-jobs").status_code == 401


def test_daily_messages_are_limited_per_user(client, monkeypatch):
    monkeypatch.setattr(database, "DAILY_MESSAGES", 2)
    agent, url = start(client, monkeypatch, [ANSWER], [ANSWER])
    for _ in range(2):
        assert client.post(f"{url}/messages", json={"text": "hi"}).status_code == 202
        wait(client, url)
    reply = client.post(f"{url}/messages", json={"text": "hi"})
    assert reply.status_code == 429 and "tomorrow" in reply.json()["detail"]
    assert client.get(url).json()["status"] == "ready" and len(agent.asked) == 2
    _, other = start(rahul := new_user("rahul@example.com"), monkeypatch, [ANSWER])
    assert rahul.post(f"{other}/messages", json={"text": "hi"}).status_code == 202


def test_password_and_token_are_not_stored(client):
    data = database.DB_FILE.read_bytes()
    assert b"long-password1" not in data
    assert client.headers["Authorization"].split()[1].encode() not in data


def test_only_newest_chats_are_kept_and_only_own_are_dropped(client, monkeypatch):
    rahul = new_user("rahul@example.com")
    _, rahul_url = start(rahul, monkeypatch)
    urls = [start(client, monkeypatch)[1] for _ in range(api.MAX_CHATS_PER_USER + 1)]
    assert client.get(urls[0]).status_code == 404 and client.get(urls[1]).status_code == 200
    assert rahul.get(rahul_url).status_code == 200
