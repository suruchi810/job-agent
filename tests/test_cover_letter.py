"""Cover letter tests with a fake LLM: free, no internet."""
from types import SimpleNamespace as NS

import pytest

from cover_letter import write_cover_letter

JOB = {"title": "Python Developer", "company": "Example Ltd", "location": "Raipur", "description": "Write Python."}


class FakeLLM:
    def __init__(self, *letters):
        self.letters, self.sent = list(letters), []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kwargs):
        self.sent.append(kwargs["messages"])
        return NS(choices=[NS(message=NS(content=self.letters.pop(0)))])


def test_letter_is_written_and_then_checked():
    llm = FakeLLM("My draft", "  The checked letter  ")
    assert write_cover_letter("I know Python", JOB, "key", "model", llm) == "The checked letter"
    assert "I know Python" in llm.sent[1][1]["content"] and "My draft" in llm.sent[1][1]["content"]
    assert "I know Python" in llm.sent[0][1]["content"] and "Example Ltd" in llm.sent[0][1]["content"]


def test_empty_letters_and_placeholders_are_not_accepted():
    llm = FakeLLM("", "Sincerely, [Your Name]", "My draft", "", "Dear Hiring Team")
    assert write_cover_letter("resume", JOB, "key", "model", llm) == "Dear Hiring Team"
    with pytest.raises(ValueError):
        write_cover_letter("resume", JOB, "key", "model", FakeLLM("", "", ""))
