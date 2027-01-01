"""Use the agent in the terminal:  python cli.py [resume.pdf]"""
import json
import sys
import tomllib
from pathlib import Path

from openai import OpenAIError

from agent import JobAgent
from analyzer import extract_text_from_pdf
from models import MODELS, DailyLimitError
from tools import TOOL_SCHEMAS, Toolbox

FOLDER = Path(__file__).parent
MODEL = MODELS[0]


def show_steps(agent):
    """Print each step. When the agent asks for approval, ask the user and continue."""
    waiting = True
    while waiting:
        waiting = False
        for step in agent.run():
            if step["type"] == "tool":
                print(f"  [tool] {step['name']}({json.dumps(step['input'], ensure_ascii=False)})")
                print(f"         -> {json.dumps(step['output'], ensure_ascii=False)[:150]}")
            elif step["type"] == "approval":
                reply = input(f"  Allow {step['name']} {step['input']}? (y/n): ")
                agent.decide(reply.strip().lower() in ("y", "yes", "haan"))
                waiting = True
            else:
                print(f"\nAgent: {step['text']}\n")


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # so emojis and Hindi print correctly on Windows
    secrets = tomllib.loads((FOLDER / ".streamlit" / "secrets.toml").read_text(encoding="utf-8"))
    api_key = secrets["GROQ_API_KEY"]
    resume_path = sys.argv[1] if len(sys.argv) > 1 else FOLDER / "sample" / "sample_resume.pdf"
    resume = extract_text_from_pdf(resume_path)
    agent = JobAgent(Toolbox(resume, api_key, MODEL), TOOL_SCHEMAS, api_key, MODEL)

    print(f"Job agent ready. Resume: {resume_path}\nType 'exit' to stop.\n")
    while True:
        try:
            text = input("You: ").strip()
        except EOFError:
            break
        if text.lower() == "exit":
            break
        if text:
            agent.ask(text)
            try:
                show_steps(agent)
            except (OpenAIError, DailyLimitError) as error:
                print(f"\nSomething went wrong: {error}\nPlease ask again.\n")


if __name__ == "__main__":
    main()
