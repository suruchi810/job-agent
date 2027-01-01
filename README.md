# 🧭 Job Agent (Python backend)

An AI agent that reads your resume, searches jobs, scores the best ones and saves the one you approve. The agent loop is written **from scratch in Python, without a framework**.

> The jobs in `jobs.json` are made-up demo data.

**React website for this agent:** [job-agent-web](https://github.com/suruchi810/job-agent-web)

## ✨ Features
- 🧠 **The LLM decides** which tool to use and when; greetings use no tool at all
- 🔧 **Four tools**: read resume, search jobs, score a job, save a job
- 👀 **Every step is visible**: tool name, input and output
- ✋ **Human approval** before anything is saved
- 🛡️ **Guardrails**: a limit on LLM calls, and errors go back to the agent so it can recover
- 🔁 **Model fallback**: when one model reaches its free daily limit, the agent moves to the next
- 🔐 **Accounts**: each user has their own login, chats, saved jobs and daily message limit
- 💻 Web page (Streamlit) and terminal version

## 🏗️ How It Works
```
User request ──► LLM ──► wants a tool? ──no──► final answer
                  ▲            │ yes
                  │            ▼
                  │     save_job? ──► ask the user (yes/no)
                  │            ▼
                  └── result ◄── our Python code runs the tool
```
- **The LLM never runs a tool.** It only sends a name and input, such as `match_score(job_id="J3")`. Our code runs the function.
- **The LLM cannot make up a score.** `save_job` uses the score recorded by `match_score`.
- **The loop always ends**: after 12 LLM calls the agent stops and says so.

| File | Job |
|---|---|
| `agent.py` | The agent loop, approval and guardrails |
| `models.py` | Moves to another model when one reaches its free daily limit |
| `tools.py` | The tools, and the descriptions the LLM reads |
| `analyzer.py` | Resume scoring, reused from my Resume Analyzer project |
| `database.py` | Accounts, login tokens and saved jobs (SQLite) |
| `app.py` / `cli.py` | Web page / terminal version |
| `api.py` | FastAPI backend for a mobile app |
| `tests/` | Tests with a fake LLM (free, no internet) |

## 🛠️ Tech Stack
Python · Streamlit · FastAPI · Groq API (OpenAI-compatible client) · pypdf · pytest

## 🚀 Run Locally
```bash
git clone https://github.com/suruchi810/job-agent.git
cd job-agent
python -m venv venv
venv\Scripts\activate          # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
```
Create `.streamlit/secrets.toml`:
```toml
GROQ_API_KEY = "your-groq-key"      # free at https://console.groq.com
```
Run:
```bash
streamlit run app.py             # web page
python cli.py my_resume.pdf      # terminal
python -m uvicorn api:app --port 8000    # API, try it at http://localhost:8000/docs
```
Tests: `pip install pytest httpx`, then `python -m pytest`

## 📱 API
| Request | What it does |
|---|---|
| `POST /signup` | Create an account (name, email, password) and get a login token |
| `POST /login` | Get a login token |
| `POST /logout` | End the login |
| `POST /chats` | Start a chat (optional resume PDF) |
| `POST /chats/{id}/messages` | Send a message; the agent works in the background |
| `GET /chats/{id}` | Status, steps so far, and any approval question |
| `POST /chats/{id}/approval` | Answer Yes or No |
| `POST /chats/{id}/retry` | Continue after an error |
| `GET /saved-jobs` | The user's saved jobs |

Every request except signup and login needs the header `Authorization: Bearer <token>`.

**How accounts are protected:** passwords are stored only as scrypt hashes, tokens only as SHA-256 hashes, and every query for saved jobs includes the user's id. After 5 wrong passwords, login for that email pauses for 5 minutes.

## ⚠️ Limits
- Emails are not verified and there is no "forgot password" yet.
- Chats are kept in memory, so they are lost when the API restarts. Accounts and saved jobs are kept.
- Put the API online only behind HTTPS, so passwords and tokens are encrypted on the way.
- The Streamlit and terminal versions have no login and share one local file, so use them only on your own computer.
- The free Groq plan allowed 100 requests a day per model when I checked, and one job search uses about 8.
- On the free Groq plan a full request can take about a minute, because the app waits when it reaches the rate limit.
- The resume text is sent to Groq to be read and scored.
