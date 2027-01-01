"""The AI part of the Resume Analyzer.

This file has no web page code. It only:
  1. reads text from a PDF
  2. builds the prompt
  3. asks the AI for a JSON answer
  4. checks that the answer is valid
Keeping it separate from app.py means we can test it without Streamlit.
"""
import json

from openai import OpenAI
from pypdf import PdfReader

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
MAX_CHARS = 15000  # cut very long text so we stay within the model's context window
LIST_FIELDS = ["matching_skills", "missing_skills", "strengths", "improvements"]

# ---------- The prompt ----------
# A good prompt has: a ROLE, the TASK, clear RULES, and the exact OUTPUT FORMAT.
SYSTEM_PROMPT = """You are an expert technical recruiter and ATS (Applicant Tracking System) reviewer.
You compare a candidate's resume with a job description and give honest, specific, helpful feedback.

Rules:
- Judge ONLY from the resume text given. Never invent skills or experience the resume does not mention.
- A skill counts as matching only if the resume clearly shows it.
- Be specific: refer to real items from the resume and the job description.
- Improvements must be practical changes the candidate can make to the resume.
- Reply with ONLY a JSON object, no other text, in exactly this format:

{
  "match_score": <integer 0-100>,
  "summary": "<2-3 sentence overall assessment>",
  "matching_skills": ["<skill found in both>", ...],
  "missing_skills": ["<skill the job needs that the resume does not show>", ...],
  "strengths": ["<strength of this candidate for this job>", ...],
  "improvements": ["<specific suggestion>", ...]
}

Scoring guide: 85-100 strong match, 65-84 good match, 40-64 partial match, 0-39 weak match.
"""

# ---------- Few-shot example ----------
# We show the AI one example question + ideal answer, so it copies the style and format.
EXAMPLE_INPUT = """RESUME:
Rahul Verma. B.Tech Computer Science, 2025.
Skills: Python, Pandas, SQL, Git.
Project: Sales dashboard in Power BI using data from a SQL database.

JOB DESCRIPTION:
Junior Data Analyst. Required: SQL, Excel, Power BI or Tableau. Python is a plus.
Good communication skills."""

EXAMPLE_OUTPUT = json.dumps({
    "match_score": 72,
    "summary": "Rahul has the core SQL and Power BI skills this role needs and a relevant dashboard project. "
               "Excel and communication are not shown, which lowers the match.",
    "matching_skills": ["SQL", "Power BI", "Python"],
    "missing_skills": ["Excel", "Communication skills"],
    "strengths": ["Hands-on Power BI dashboard built on SQL data", "Python and Pandas as a bonus skill"],
    "improvements": [
        "Add Excel to the skills section if you have used it, with an example such as pivot tables",
        "Describe the business result of the sales dashboard, for example who used it and what it showed",
        "Mention a presentation or team project to show communication skills",
    ],
}, indent=2)


def extract_text_from_pdf(file):
    """Read all the text from a PDF file and return it as one string."""
    reader = PdfReader(file)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages).strip()


def build_messages(resume_text, job_description):
    """Put together everything the AI will read: rules, example, then the real task."""
    task = (
        f"RESUME:\n{resume_text[:MAX_CHARS]}\n\n"
        f"JOB DESCRIPTION:\n{job_description[:MAX_CHARS]}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": EXAMPLE_INPUT},         # example question
        {"role": "assistant", "content": EXAMPLE_OUTPUT},   # example ideal answer
        {"role": "user", "content": task},                  # the real question
    ]


def parse_json(text):
    """Turn the AI's reply into a Python dictionary.

    Even when asked for only JSON, a model sometimes adds extra words around it,
    so we cut out the part from the first { to the last }.
    """
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found in the AI reply")
    return json.loads(text[start:end + 1])


def verdict_from_score(score):
    """Our code, not the AI, decides the label, so it always matches the score."""
    if score >= 85:
        return "Strong match"
    if score >= 65:
        return "Good match"
    if score >= 40:
        return "Partial match"
    return "Weak match"


def validate(result):
    """Check the AI's answer has the right fields and types. Never trust AI output blindly."""
    if not isinstance(result, dict):
        raise ValueError("The AI reply is not a JSON object")

    score = max(0, min(100, int(result["match_score"])))  # force it into 0-100
    clean = {
        "match_score": score,
        "verdict": verdict_from_score(score),
        "summary": str(result.get("summary", "")).strip(),
    }
    for field in LIST_FIELDS:
        value = result.get(field, [])
        if not isinstance(value, list):
            raise ValueError(f"'{field}' should be a list")
        clean[field] = [str(item).strip() for item in value if str(item).strip()]
    return clean


def analyze_resume(resume_text, job_description, api_key, model, retries=2):
    """Send the resume and job description to the AI and return a checked result dictionary."""
    client = OpenAI(base_url=GROQ_BASE_URL, api_key=api_key, timeout=60, max_retries=2)
    messages = build_messages(resume_text, job_description)

    last_error = None
    for _ in range(retries + 1):  # if the answer is broken, ask again
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,                          # low = consistent, factual answers
            response_format={"type": "json_object"},  # JSON mode: ask the API for valid JSON
        )
        text = response.choices[0].message.content or ""
        try:
            return validate(parse_json(text))
        except (ValueError, KeyError, TypeError) as error:
            last_error = error

    raise ValueError(f"The AI did not return a valid answer after {retries + 1} tries: {last_error}")
