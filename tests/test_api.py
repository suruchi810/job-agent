"""API tests with a fake agent: free, no internet."""
import json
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

    def state(self):
        return {"asked": self.asked}

    def load_state(self, state):
        self.asked = state["asked"]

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
    assert client.post("/resume", files={"resume": ("a.pdf", b"not a pdf")}).status_code == 400
    assert client.post("/resume", files={"resume": ("a.pdf", b"x" * (api.MAX_PDF_BYTES + 1))}).status_code == 413
    assert client.get("/resume").json() == {"name": None}


# ---------- Saved resume and chats ----------
def upload(client, name="cv.pdf"):
    with open(api.SAMPLE_RESUME, "rb") as pdf:
        return client.post("/resume", files={"resume": (name, pdf)})


def test_saved_resume_is_used_for_new_chats(client, monkeypatch):
    seen = []
    monkeypatch.setattr(api, "extract_text_from_pdf", lambda file: "sample" if file == api.SAMPLE_RESUME else "my own")
    monkeypatch.setattr(api, "make_agent", lambda text, user_id: seen.append(text) or FakeAgent())
    client.post("/chats")
    assert upload(client).json() == {"name": "cv.pdf"}
    assert client.get("/resume").json() == {"name": "cv.pdf"}
    client.post("/chats")
    new_user("rahul@example.com").post("/chats")
    assert seen == ["sample", "my own", "sample"]


def test_chat_survives_a_server_restart(client, monkeypatch):
    agent, url = start(client, monkeypatch, [APPROVAL])
    client.post(f"{url}/messages", json={"text": "save the best job"})
    before = wait(client, url)
    api.chats.clear()  # like a restart
    new_agent = FakeAgent([ANSWER])
    monkeypatch.setattr(api, "make_agent", lambda text, user_id: new_agent)
    assert client.get("/chats").json() == [{"id": url.split("/")[-1], "title": "save the best job"}]
    assert client.get(url).json() == before and new_agent.asked == ["save the best job"]
    client.post(f"{url}/approval", json={"approved": True})
    assert wait(client, url)["steps"][-1] == ANSWER


def test_restart_in_the_middle_of_work_can_be_continued(client, monkeypatch):
    gate = threading.Event()
    _, url = start(client, monkeypatch, [gate])
    client.post(f"{url}/messages", json={"text": "hi"})
    old = api.chats.pop(url.split("/")[-1])
    monkeypatch.setattr(api, "make_agent", lambda text, user_id: FakeAgent([ANSWER]))
    chat = client.get(url).json()
    gate.set()
    while old.status == "working":
        time.sleep(0.01)
    assert chat["status"] == "failed" and "restarted" in chat["error"]
    client.post(f"{url}/retry")
    assert wait(client, url)["steps"][-1] == ANSWER


def test_deleted_chat_does_not_come_back(client, monkeypatch):
    gate = threading.Event()
    _, url = start(client, monkeypatch, [gate, ANSWER])
    client.post(f"{url}/messages", json={"text": "hi"})
    chat = api.chats[url.split("/")[-1]]
    assert client.delete(url).status_code == 200
    gate.set()
    while chat.status == "working":
        time.sleep(0.01)
    assert client.get(url).status_code == 404 and client.get("/chats").json() == []


def test_deleting_the_resume_deletes_its_text_everywhere(client, monkeypatch):
    _, sample_url = start(client, monkeypatch, [ANSWER])
    client.post(f"{sample_url}/messages", json={"text": "with sample"})
    wait(client, sample_url)
    monkeypatch.setattr(api, "extract_text_from_pdf", lambda file: "my secret phone number")
    upload(client)
    _, own_url = start(client, monkeypatch, [ANSWER])
    client.post(f"{own_url}/messages", json={"text": "with my resume"})
    wait(client, own_url)
    assert client.delete("/resume").json() == {"name": None}
    assert client.get(own_url).status_code == 404 and client.get(sample_url).status_code == 200
    with database.connect() as db:
        rows = [tuple(row) for table in ("users", "chats") for row in db.execute(f"SELECT * FROM {table}")]
    assert "secret phone" not in str(rows)


def test_real_agent_state_can_be_saved_and_loaded(client):
    user_id = database.check_password("priya@example.com", "long-password1")
    agent = api.make_agent("resume", user_id)
    agent.ask("mere liye job dhoondo")
    agent.toolbox.jobs["J1"], agent.toolbox.scores["J1"] = {"uid": "u1", "title": "Dev"}, 70
    text = json.dumps(agent.state())
    assert agent.toolbox.api_key not in text
    copy = api.make_agent("resume", user_id)
    copy.load_state(json.loads(text))
    assert copy.state() == agent.state() and copy.language == "Hinglish"


def test_daily_limit_is_explained(client, monkeypatch):
    _, url = start(client, monkeypatch, [api.DailyLimitError("limit finished")])
    client.post(f"{url}/messages", json={"text": "hi"})
    chat = wait(client, url)
    assert chat["status"] == "failed" and chat["error"] == "limit finished"


# ---------- Accounts ----------
JOB = {"id": "real-2", "title": "AI Developer", "company": "Example Ltd", "location": "Bhilai",
       "apply_link": "https://jobs.example/2", "score": 80, "reason": "fits", "saved_on": "2027-01-01",
       "description": "Write Python."}
SHOWN_JOB = {**JOB, "status": "Saved", "cover_letter": ""}
del SHOWN_JOB["description"]  # long, and the website does not need it


def test_everything_needs_a_login(client, monkeypatch):
    _, url = start(client, monkeypatch)
    for headers in ({}, {"Authorization": "Bearer wrong"}):
        visitor = TestClient(api.app, headers=headers)
        for method, path in [
            ("GET", "/saved-jobs"), ("POST", "/chats"), ("GET", url), ("POST", f"{url}/messages"),
            ("POST", f"{url}/approval"), ("POST", f"{url}/retry"), ("GET", "/locations"), ("PUT", "/locations"),
            ("GET", "/chats"), ("DELETE", url), ("POST", f"{url}/jobs/J1/save"), ("DELETE", "/saved-jobs/x"),
            ("PATCH", "/saved-jobs/x"), ("POST", "/saved-jobs/x/cover-letter"), ("GET", "/resume"), ("POST", "/resume"), ("DELETE", "/resume"),
        ]:
            assert visitor.request(method, path, json={"text": "hi", "approved": True}).status_code == 401, path


def test_each_user_sees_only_their_own_jobs(client):
    rahul = new_user("rahul@example.com")
    priya_jobs = database.UserJobs(database.check_password("priya@example.com", "long-password1"))
    assert priya_jobs.add(JOB) and not priya_jobs.add(JOB)
    assert client.get("/saved-jobs").json() == [SHOWN_JOB]
    assert rahul.get("/saved-jobs").json() == []
    rahul_jobs = database.UserJobs(database.check_password("rahul@example.com", "long-password1"))
    assert rahul_jobs.add(JOB)  # both users may save the same job


def test_save_and_remove_buttons(client):
    url = f"/chats/{client.post('/chats').json()['chat_id']}"
    toolbox = api.chats[url.split("/")[-1]].agent.toolbox
    for number, uid in enumerate(("a/b+c==", "u2"), start=1):
        toolbox.jobs[f"J{number}"] = {"uid": uid, "title": "Dev", "company": "X", "location": "Raipur", "apply_link": "",
                                       "description": "Write Python."}
    toolbox.scores["J2"] = 0
    assert client.post(f"{url}/jobs/J9/save").status_code == 404
    client.post(f"{url}/jobs/J1/save")
    client.post(f"{url}/jobs/J1/save")  # a double click saves it once
    saved = client.post(f"{url}/jobs/J2/save").json()
    assert [(job["id"], job["score"]) for job in saved] == [("a/b+c==", None), ("u2", 0)]

    rahul = new_user("rahul@example.com")
    assert rahul.post(f"{url}/jobs/J1/save").status_code == 404
    rahul.delete("/saved-jobs/u2")
    assert len(client.get("/saved-jobs").json()) == 2
    assert [job["id"] for job in client.delete("/saved-jobs/a%2Fb%2Bc%3D%3D").json()] == ["u2"]


@pytest.fixture
def saved(client):
    """One saved job. Its id has the characters that are difficult in a web address."""
    database.UserJobs(database.check_password("priya@example.com", "long-password1")).add({**JOB, "id": "a/b=="})
    return "/saved-jobs/a%2Fb%3D%3D"


def test_job_status(client, saved):
    assert client.patch(saved, json={"status": "Applied"}).json()[0]["status"] == "Applied"
    assert client.patch(saved, json={"status": "Hired!"}).status_code == 422
    new_user("rahul@example.com").patch(saved, json={"status": "Offer"})
    assert client.get("/saved-jobs").json()[0]["status"] == "Applied"


def test_cover_letter(client, saved, monkeypatch):
    seen = []
    monkeypatch.setattr(api, "write_cover_letter", lambda resume, job, *rest: seen.append((resume, job)) or "Dear Hiring Team")
    reply = client.post(f"{saved}/cover-letter")
    assert reply.status_code == 400 and "Upload your own resume" in reply.json()["detail"] and not seen
    upload(client)
    assert client.post(f"{saved}/cover-letter").json()[0]["cover_letter"] == "Dear Hiring Team"
    assert "Python" in seen[0][0] and seen[0][1]["description"] == "Write Python."
    job = client.patch(saved, json={"cover_letter": "My own words"}).json()[0]
    assert job["cover_letter"] == "My own words" and job["status"] == "Saved"
    assert client.patch(saved, json={"cover_letter": "x" * 5001}).status_code == 422

    rahul = new_user("rahul@example.com")
    assert rahul.post(f"{saved}/cover-letter").status_code == 404
    rahul.patch(saved, json={"cover_letter": "hacked"})
    assert client.get("/saved-jobs").json()[0]["cover_letter"] == "My own words"
    client.delete("/resume")
    assert client.get("/saved-jobs").json()[0]["cover_letter"] == ""


def test_cover_letter_errors_and_limit(client, saved, monkeypatch):
    upload(client)

    def fail(error):
        def write(*args):
            raise error
        monkeypatch.setattr(api, "write_cover_letter", write)
        return client.post(f"{saved}/cover-letter")

    assert fail(api.DailyLimitError("limit finished")).json()["detail"] == "limit finished"
    reply = fail(ValueError("secret detail"))
    assert reply.status_code == 502 and "secret" not in reply.text
    monkeypatch.setattr(database, "DAILY_MESSAGES", 2)
    assert client.post(f"{saved}/cover-letter").status_code == 429


def test_other_users_cannot_open_my_chat(client, monkeypatch):
    agent, url = start(client, monkeypatch, [APPROVAL])
    client.post(f"{url}/messages", json={"text": "save"})
    wait(client, url)
    rahul = new_user("rahul@example.com")
    assert rahul.get(url).status_code == 404
    rahul.delete(url)
    assert client.get(url).status_code == 200
    api.chats.clear()  # also when the chat is only in the database
    assert rahul.get(url).status_code == 404 and rahul.get("/chats").json() == []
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


def test_locations_are_saved_for_each_user(client):
    put = lambda *places: client.put("/locations", json={"locations": places})
    assert client.get("/locations").json() == ["Bhilai", "Raipur", "India"]
    user_id = database.check_password("priya@example.com", "long-password1")
    toolbox = api.make_agent("resume", user_id).toolbox
    assert put("Pune", " raipur ", "PUNE", "New  Delhi").json() == ["Pune", "raipur", "New Delhi"]
    assert client.get("/locations").json() == toolbox.get_places() == ["Pune", "raipur", "New Delhi"]  # open chats too
    assert new_user("rahul@example.com").get("/locations").json() == ["Bhilai", "Raipur", "India"]


def test_bad_locations_are_refused(client):
    for places in ([], ["A"], ["Pune1"], ["<b>"], ["x" * 41], ["Pune", "Delhi", "Mumbai", "Chennai", "Kochi", "Surat"]):
        assert client.put("/locations", json={"locations": places}).status_code == 400, places
    assert client.get("/locations").json() == ["Bhilai", "Raipur", "India"]


def test_login_returns_the_name(client):
    reply = client.post("/login", json={"email": "priya@example.com", "password": "long-password1"})
    assert reply.json()["name"] == "Priya Sharma"


def test_old_database_gets_the_new_columns(monkeypatch, tmp_path):
    monkeypatch.setattr(database, "DB_FILE", tmp_path / "old.db")
    with database.connect() as db:
        db.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT UNIQUE NOT NULL, "
                   "salt BLOB NOT NULL, password_hash BLOB NOT NULL)")
        db.execute("CREATE TABLE saved_jobs (user_id INTEGER, id TEXT, title TEXT, location TEXT, score INTEGER, "
                   "reason TEXT, saved_on TEXT, PRIMARY KEY (user_id, id))")
        db.execute("INSERT INTO saved_jobs VALUES (1, 'J1', 'Old job', 'Raipur', 70, 'fits', '2026-12-01')")
        db.execute("INSERT INTO users VALUES (1, 'old@example.com', x'00', x'00')")
    database.create_tables()
    database.create_tables()  # a second start must not fail
    assert database.get_name(1) == ""
    assert database.UserJobs(1).load()[0]["title"] == "Old job" and database.UserJobs(1).load()[0]["status"] == "Saved"
    assert database.UserJobs(1).add(JOB)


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
    wait(rahul, other)


def test_password_and_token_are_not_stored(client):
    data = database.DB_FILE.read_bytes()
    assert b"long-password1" not in data
    assert client.headers["Authorization"].split()[1].encode() not in data


def test_only_newest_chats_are_kept_and_only_own_are_dropped(client, monkeypatch):
    monkeypatch.setattr(database, "MAX_SAVED_CHATS", 4)
    rahul = new_user("rahul@example.com")
    _, rahul_url = start(rahul, monkeypatch)
    urls = [start(client, monkeypatch)[1] for _ in range(5)]
    assert len([chat for chat in api.chats.values()]) == api.MAX_OPEN_CHATS + 1
    assert client.get(urls[0]).status_code == 404
    assert all(client.get(url).status_code == 200 for url in urls[1:])
    assert rahul.get(rahul_url).status_code == 200
