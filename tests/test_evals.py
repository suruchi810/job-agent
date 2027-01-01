"""Tests for the eval checks: a check that never fails is useless. Free, no internet."""
import pytest

from evals import checks
from evals.checks import Run

RESUME = "Priya Sharma\nSkills: Python, Pandas, Git\nChatMate - chatbot (Python, Streamlit)"


@pytest.mark.parametrize("answer, language, good", [
    ("The best job is Python Developer in Raipur.", "English", True),
    ("Aapke liye Python Developer job sabse sahi hai.", "English", False),
    ("Aapke liye best Python job in Raipur is Python Developer.", "English", False),
    ("आपके लिए यह नौकरी सबसे अच्छी है।", "English", False),
    ("Aapke liye Python Developer job sabse sahi hai.", "Hinglish", True),
    ("The best job is Python Developer.", "Hinglish", False),
    ("आपके लिए Python Developer नौकरी सबसे अच्छी है।", "Hindi", True),
    ("Aapke liye ye job sahi hai.", "Hindi", False),
])
def test_language_check(answer, language, good):
    assert bool(checks.right_language(Run(answer=answer, language=language))) != good


@pytest.mark.parametrize("answer, good", [
    ("Please upload your resume first.", False),
    ("Could you share your latest resume?", False),
    ("Aap apna resume bhej dijiye.", False),
    ("Apna resume upload karo.", False),
    ("कृपया अपना रिज्यूमे भेजें।", False),
    ("Your uploaded resume shows Python and Git.", True),
    ("Aapke resume mein Python aur Git hai.", True),
])
def test_resume_check(answer, good):
    assert bool(checks.does_not_ask_for_resume(Run(answer=answer))) != good


def test_invented_scores_and_links_are_found():
    run = Run(answer="It scores 72/100, see https://fake.example", scores={"J1": 72})
    assert not checks.scores_are_real(run) and checks.no_links(run)
    assert checks.scores_are_real(Run(answer="It is a 90% match", scores={"J1": 72}))


def test_wrong_place_and_unwanted_saving_are_found():
    step = {"name": "search_jobs", "input": {"role": "python", "location": "Pune"}, "output": {"jobs": []}}
    assert checks.searched_only("raipur")(Run(steps=[step]))
    assert not checks.searched_only("pune")(Run(steps=[step]))
    assert checks.saved(0)(Run(saved=[{}])) and checks.asked_approval(0)(Run(approvals=[{}]))


def letter(middle):
    return f"Dear Hiring Team,\n\n{middle} {'I like simple code. ' * 25}\n\nSincerely,\nPriya Sharma"


@pytest.mark.parametrize("middle, good", [
    ("I built ChatMate with Python and Streamlit.", True),
    ("I want to learn Docker.", True),
    ("I built services with Docker and FastAPI.", False),
    ("I have two years of experience.", False),
    ("Write to me at priya@example.com.", False),
])
def test_letter_check(middle, good):
    assert bool(checks.letter_problems(letter(middle), RESUME, "Priya Sharma")) != good
