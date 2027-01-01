"""The web page of the Job Agent. The agent loop is in agent.py and the tools are in tools.py."""
from pathlib import Path

import streamlit as st

from agent import JobAgent
from analyzer import extract_text_from_pdf
from job_search import JobSearch
from models import MODELS
from tools import TOOL_SCHEMAS, FileJobs, Toolbox

st.set_page_config(page_title="Job Agent", page_icon="🧭")

SAMPLE_RESUME = Path(__file__).parent / "sample" / "sample_resume.pdf"


def get_secret(name):
    """Read a key from secrets.toml (or Streamlit Cloud secrets). Return None if missing."""
    try:
        return st.secrets[name]
    except Exception:
        return None


def show_tool_step(step):
    """Show one tool call: its name, what the LLM sent, and what came back."""
    icon = "⚠️" if "error" in step["output"] else "🔧"
    with st.expander(f"{icon} {step['name']}"):
        st.caption("Input (chosen by the LLM)")
        st.json(step["input"])
        st.caption("Output (from our Python code)")
        st.json(step["output"])


def show_item(item):
    if item["type"] == "tool":
        show_tool_step(item)
    elif item["type"] in ("user", "answer"):
        with st.chat_message("user" if item["type"] == "user" else "assistant"):
            st.markdown(item["text"])


def run_agent():
    """Run the agent and show each step live, until it answers or needs approval."""
    state = st.session_state
    state.failed = False
    try:
        with st.spinner("The agent is working..."):
            for step in state.agent.run():
                if step["type"] == "approval":
                    state.approval = step
                else:
                    state.chat.append(step)
                    show_item(step)
    except Exception as e:
        state.failed = True
        state.error = str(e)
    st.rerun()


# ---------- Optional password protection ----------
app_password = get_secret("APP_PASSWORD")
if app_password:
    if st.text_input("Password", type="password") != app_password:
        st.info("Enter the password to use the app.")
        st.stop()

api_key = get_secret("GROQ_API_KEY")
if not api_key:
    st.error("Missing GROQ_API_KEY. Add it to `.streamlit/secrets.toml` (or to Secrets on Streamlit Cloud).")
    st.stop()

# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")
    model = st.selectbox("Model", MODELS)
    uploaded_pdf = st.file_uploader("Your resume (PDF)", type="pdf")
    st.caption("No file? A sample resume is used. The resume text is sent to Groq.")
    new_chat = st.button("🗑️ New chat")

try:
    resume_text = extract_text_from_pdf(uploaded_pdf or SAMPLE_RESUME)
except Exception as e:
    st.error(f"Could not read that PDF: {e}")
    st.stop()
if not resume_text:
    st.error("No text found in the PDF. It may be a scanned image.")
    st.stop()

# A new resume or model needs a new agent, because the agent remembers the old one.
state = st.session_state
setup = (model, resume_text)
if new_chat or state.get("setup") != setup:
    state.setup = setup
    toolbox = Toolbox(resume_text, api_key, model, JobSearch(get_secret("JSEARCH_API_KEY")))
    state.agent = JobAgent(toolbox, TOOL_SCHEMAS, api_key, model)
    state.chat = []
    state.approval = None
    state.failed = False

with st.sidebar:
    st.header("⭐ Saved jobs")
    saved_jobs = FileJobs().load()
    for job in saved_jobs:
        st.markdown(f"**{job['title']}**, {job['location']} ({job['score'] or '-'}/100)")
        st.caption(job["reason"])
        if job.get("apply_link"):
            st.link_button("Apply", job["apply_link"])
    if not saved_jobs:
        st.caption("Nothing saved yet")

# ---------- Chat ----------
st.title("🧭 Job Agent")
st.caption("An AI agent that reads your resume, searches jobs, scores them and saves the best one.")

for item in state.chat:
    show_item(item)

busy = bool(state.approval or state.failed)
question = st.chat_input("Example: Find the best job for my resume and save it", disabled=busy)

if state.approval:
    request = state.approval["input"]
    st.warning(f"The agent wants to save job **{request.get('job_id')}**: {request.get('reason', '')}")
    yes, no = st.columns(2)
    approved = yes.button("✅ Yes, save it", use_container_width=True)
    rejected = no.button("❌ No", use_container_width=True)
    if approved or rejected:
        state.approval = None
        state.agent.decide(approved)
        run_agent()
elif state.failed:
    st.error(f"Something went wrong: {state.error}")
    if st.button("🔄 Try again"):
        run_agent()
elif question:
    message = {"type": "user", "text": question}
    state.chat.append(message)
    show_item(message)
    state.agent.ask(question)
    run_agent()
