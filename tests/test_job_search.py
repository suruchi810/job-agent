"""Tests for the real job search, with a fake API reply: no internet, no requests used."""
import io
import urllib.error

import pytest

import job_search
from job_search import JobSearch, JobSearchError


def raw(number, city="Bhilai", state="Chhattisgarh", **changes):
    """One job in the format of the JSearch API."""
    return {
        "job_uid": f"u{number}", "job_title": f"Job {number}", "employer_name": "Example Ltd", "job_city": city,
        "job_state": state, "job_country": "IN", "job_is_remote": False, "job_apply_link": "https://jobs.example/1",
        "job_posted_at": "2 days ago",
        "job_publisher": "LinkedIn", "job_description": "Write Python.", **changes,
    }


@pytest.fixture
def api(monkeypatch):
    """Set api.jobs to choose the reply. api.sent records every request."""
    class Api:
        jobs, sent = [], []

        def fetch(self, key, params):
            self.sent.append(params)
            return {"status": "OK", "data": {"jobs": self.jobs, "cursor": None}}

    fake = Api()
    fake.sent = []
    monkeypatch.setattr(job_search, "_fetch", fake.fetch)
    monkeypatch.setattr(job_search, "_cache", {})
    return fake


def titles(role, place):
    return [job["title"] for job in JobSearch("key").search(role, place)]


def test_jobs_from_other_places_are_not_shown(api):
    api.jobs = [raw(1), raw(2, "Pune", "Maharashtra"), raw(3, "Austin", "TX", job_country="US")]
    assert titles("python", "Bhilai, Chhattisgarh") == ["Job 1"]
    assert titles("python", "Raipur") == []
    assert titles("python", "India") == ["Job 1", "Job 2"]
    assert titles("python", "Chhattisgarh") == ["Job 1"]


def test_both_names_of_a_city_work(api):
    api.jobs = [raw(1, "Bengaluru", "Karnataka")]
    assert titles("python", "Bangalore") == ["Job 1"]


def test_remote(api):
    api.jobs = [raw(1), raw(2, job_is_remote=True)]
    assert titles("python", "Remote") == ["Job 2"]
    assert api.sent[0]["work_from_home"] == "true"


def test_missing_details_are_not_invented(api):
    api.jobs = [{"job_id": "x", "job_title": "Developer", "job_country": "IN", "job_apply_link": "javascript:alert(1)"}]
    job = JobSearch("key").search("python", "India")[0]
    assert job["company"] == "Company not mentioned" and job["experience"] == "Not mentioned"
    assert job["skills"] == [] and job["apply_link"] == ""


@pytest.mark.parametrize("text, expected", [
    ("Experience: 3-6 years. Shift: Night", "3-6 years"),
    ("5+ years of professional experience using Python", "5+ years"),
    ("Experience: 37 years", "Not mentioned"),
    ("Experience: 3\u20117 years", "3-7 years"),
    ("5-8 years of hands-on Python", "5-8 years"),
    ("with 1 - 3 years of experience", "1-3 years"),
    ("Experience: 7–12 Years", "7-12 years"),
    ("We have been in business for 20 years.", "Not mentioned"),
    ("Our firm is 20 years old and has offices in many cities of India and abroad. Experience: 2 years", "2+ years"),
    ("", "Not mentioned"),
])
def test_experience_is_read_from_the_description(text, expected):
    assert job_search.find_experience(text) == expected


def test_skills_are_read_from_the_description():
    assert job_search.find_skills("React Native app, JavaScript and REST APIs.") == ["React Native", "JavaScript", "REST API"]
    assert job_search.find_skills("C++, C# and .NET") == ["C++", "C#", ".NET"]
    assert job_search.find_skills("digital storage legit") == []


def test_same_search_uses_one_request(api):
    api.jobs = [raw(1)]
    titles("Python  Developer", "Bhilai")
    titles("python developer", "bhilai")
    assert len(api.sent) == 1 and api.sent[0]["country"] == "in"


def test_empty_replies(api, monkeypatch):
    for reply in ({}, {"data": None}, {"data": {"jobs": None}}):
        monkeypatch.setattr(job_search, "_fetch", lambda key, params: reply)
        monkeypatch.setattr(job_search, "_cache", {})
        assert titles("python", "India") == []


def test_missing_key_is_an_error_not_an_empty_list():
    with pytest.raises(JobSearchError, match="not set up"):
        JobSearch(None).search("python", "India")


@pytest.mark.parametrize("code, message", [(429, "limit"), (401, "not working"), (500, "not working")])
def test_service_errors(monkeypatch, code, message):
    def fail(request, timeout):
        raise urllib.error.HTTPError("url", code, "secret details", {}, io.BytesIO())

    monkeypatch.setattr(job_search.urllib.request, "urlopen", fail)
    monkeypatch.setattr(job_search, "_cache", {})
    with pytest.raises(JobSearchError, match=message) as error:
        JobSearch("my-key").search("python", "India")
    assert "my-key" not in str(error.value) and "secret" not in str(error.value)
