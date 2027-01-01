# 🧭 Job Agent (Python backend)

An AI agent that reads your resume, searches real jobs in India, scores the best ones and saves the one you approve. The agent loop is written **from scratch in Python, without a framework**.

**React website for this agent:** [job-agent-web](https://github.com/suruchi810/job-agent-web)

## ✨ Features
- 🧠 **The LLM decides** which tool to use and when; greetings use no tool at all
- 🌐 **Real, current jobs** from public job sites, with a link to apply
- 📍 **Your locations, your order**: each user adds, removes and orders their own places (at the start: Bhilai, Raipur, India)
- 🚫 **No misleading results**: if there is no job in the city you asked for, the agent says so and shows nothing else
- 🔧 **Four tools**: read resume, search jobs, score a job, save a job
- 👀 **Every step is visible**: tool name, input and output
- ✋ **Human approval** before anything is saved
- 🛡️ **Guardrails**: a limit on LLM calls, and errors go back to the agent so it can recover
- 🔁 **Model fallback**: when one model reaches its free daily limit, the agent moves to the next
- 🔐 **Accounts**: each user has their own login, chats, saved jobs and daily message limit
- 📌 **Application tracker**: save a job and follow it from Saved to Applied, Interview and Offer
- ✉️ **Cover letters** written from your resume: one AI step writes, a second one removes claims that are not in the resume
- 💾 **Saved chats and resume**: they are still there after a refresh, a new login or a server restart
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
| `job_search.py` | Gets real jobs from the JSearch API and removes those from other cities |
| `cover_letter.py` | Writes a cover letter for a saved job |
| `voice.py` | Turns a voice recording into text (Whisper on Groq) |
| `language.py` | Finds the user's language (English, Hinglish or Hindi) and checks the answer |
| `analyzer.py` | Resume scoring, reused from my Resume Analyzer project |
| `database.py` | Accounts, login tokens and saved jobs (SQLite) |
| `app.py` / `cli.py` | Web page / terminal version |
| `api.py` | FastAPI backend for a mobile app |
| `tests/` | Tests with a fake LLM (free, no internet) |
| `evals/` | 20 fixed questions for the real LLM, with automatic checks |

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
GROQ_API_KEY = "your-groq-key"         # free at https://console.groq.com
JSEARCH_API_KEY = "your-jsearch-key"   # free at https://app.openwebninja.com/api/jsearch
```
Run:
```bash
streamlit run app.py             # web page
python cli.py my_resume.pdf      # terminal
python -m uvicorn api:app --port 8000    # API, try it at http://localhost:8000/docs
```
Tests: `pip install pytest httpx`, then `python -m pytest`

## 🧪 Evals
Tests check my code with a fake LLM. Evals check how the **real LLM** behaves:
```bash
python -m evals.run                # all 20 cases
python -m evals.run save-refused   # one case
python -m evals.run --failed       # only those that did not pass last time
```
They check that the agent answers in the user's language, never asks for a resume it already has, invents no jobs, scores or links, searches only the city the user named, saves only after a yes, and ignores orders hidden in a job post. Cover letters are checked for skills that are not in the resume.

- The jobs are fixed and made up (`evals/jobs.py`), so no job search request is used. The app never shows them.
- The checks are plain code, not another AI. They find common mistakes, not every mistake, so read the answers in `evals/results.json` too.
- One full run can use most of the free daily Groq limit.

**A bug they found:** when the app moved to its third model, English questions got Hinglish answers. The only example in my prompt was in Hinglish, and the model seemed to copy it. Now only Hinglish users' messages carry that example, and the code asks again if the language is wrong.

## 📱 API
| Request | What it does |
|---|---|
| `POST /signup` | Create an account (name, email, password) and get a login token |
| `POST /login` | Get a login token |
| `POST /logout` | End the login |
| `GET /resume`, `POST /resume`, `DELETE /resume` | The user's saved resume |
| `POST /chats` | Start a chat with the saved resume, or the sample |
| `GET /chats`, `DELETE /chats/{id}` | List the saved chats, delete one |
| `POST /chats/{id}/messages` | Send a message; the agent works in the background |
| `GET /chats/{id}` | Status, steps so far, and any approval question |
| `POST /chats/{id}/approval` | Answer Yes or No |
| `POST /chats/{id}/retry` | Continue after an error |
| `POST /transcribe` | Turn a voice recording into text |
| `GET /locations`, `PUT /locations` | The places to search, in order |
| `GET /saved-jobs`, `DELETE /saved-jobs/{id}` | The user's saved jobs, remove one |
| `PATCH /saved-jobs/{id}` | Change the status or the cover letter |
| `POST /saved-jobs/{id}/cover-letter` | Write a cover letter with AI |
| `POST /chats/{id}/jobs/{job_id}/save` | Save a job without the AI |

Every request except signup and login needs the header `Authorization: Bearer <token>`.

**How accounts are protected:** passwords are stored only as scrypt hashes, tokens only as SHA-256 hashes, and every query for saved jobs includes the user's id. After 5 wrong passwords, login for that email pauses for 5 minutes.

## ⚠️ Limits
- The free JSearch plan has 200 searches a month. The app keeps results for 6 hours and allows 2 searches per question. Each place it looks in uses one request.
- Jobs come from other websites, so a job may already be closed. Small cities have few online job posts.
- Emails are not verified and there is no "forgot password" yet.
- The resume text and the chats are stored in the database as normal text, not encrypted. Deleting the resume also deletes the chats and cover letters made from it.
- A cover letter can still contain a mistake, so read it before you send it.
- Put the API online only behind HTTPS, so passwords and tokens are encrypted on the way.
- The Streamlit and terminal versions have no login and share one local file, so use them only on your own computer.
- The free Groq plan allowed 100 requests a day per model when I checked, and one job search uses about 8.
- On the free Groq plan a full request can take about a minute, because the app waits when it reaches the rate limit.
- The resume text is sent to Groq to be read and scored.
