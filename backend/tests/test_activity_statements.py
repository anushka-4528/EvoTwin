"""The twin follows activities the user starts or stops, however they phrase it."""

import uuid

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.atee import _same, analyse_feedback, classify_and_score, classify_feedback, learnable_statements

client = TestClient(app)


def _user(preferred, avoided=()):
    email = f"activity-{uuid.uuid4().hex[:8]}@example.com"
    token = client.post("/api/auth/register", json={"email": email, "password": "password123", "full_name": "Test"}).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    response = client.post("/api/auth/onboarding", headers=headers, json={
        "full_name": "Test", "age": 30, "gender": "Female", "goals": ["Stay fit"], "activity_level": "moderate",
        "sleep_hours": 7, "dietary_preferences": [], "exercise_preferences": [], "preferred_activities": list(preferred),
        "avoided_activities": list(avoided), "health_consent": "Yes", "health_conditions": [], "allergies": []})
    assert response.status_code == 200, response.text
    return headers


def _say(headers, text):
    session = client.post("/api/chat/sessions", headers=headers, json={"title": "t"}).json()["id"]
    response = client.post(f"/api/chat/sessions/{session}/messages", headers=headers, json={"content": text})
    assert response.status_code == 200, response.text
    return response.json()


def _profile(headers):
    return client.get("/api/twin", headers=headers).json()["profile"]


@pytest.mark.parametrize("text, value, negate", [
    ("I no longer run", "Run", True),
    ("I no longer run because of an injury", "Run", True),
    ("I'm no longer cycling to work", "Cycling to work", True),
    ("I don't run anymore", "Run", True),
    ("I stopped running", "Running", True),
    ("I started swimming twice a week", "Swimming", False),
    ("I've recently taken up yoga", "Yoga", False),
    ("I started going hiking this week", "Hiking", False),
    ("I now swim every morning", "Swim", False),
    ("I do pilates now", "Pilates", False),
])
def test_started_and_stopped_activities(text, value, negate):
    assert learnable_statements(text)
    signals = classify_and_score(analyse_feedback(text), "neutral")
    assert [(s.kind, s.value, s.negate, s.memory_type) for s in signals] == [("activity_preference", value, negate, "long_term")]


@pytest.mark.parametrize("text", [
    "I started running a business", "I started running late", "I started training as a nurse",
    "I no longer have a headache", "I started a new job", "Should I start swimming?",
])
def test_unrelated_statements_are_not_activities(text):
    assert not [s for s in analyse_feedback(learnable_statements(text)) if s.kind.startswith("activity")]


def test_word_forms_match_without_merging_different_activities():
    assert _same("Run", "Running") and _same("Cycle", "Cycling") and _same("Swim", "Swimming")
    assert not _same("Rowing", "Running") and not _same("Walking", "Swimming")


def test_no_longer_removes_a_saved_activity():
    headers = _user(["Running", "Walking"])
    _say(headers, "I no longer run.")
    assert _profile(headers)["preferred_activities"] == ["Walking"]


def test_started_adds_an_activity():
    headers = _user(["Walking"])
    _say(headers, "I started swimming twice a week.")
    assert _profile(headers)["preferred_activities"] == ["Walking", "Swimming"]


def test_stopping_an_avoided_activity_does_not_propose_it_as_a_preference():
    assert not classify_feedback("I don't run anymore")["activity_changes"]
    headers = _user([], ["Run"])
    _say(headers, "I don't run anymore.")
    assert client.get("/api/twin/evolution/pending", headers=headers).json() == []
    assert _profile(headers)["avoided_activities"] == ["Run"]


@pytest.mark.parametrize("text", ["I no longer eat meat.", "I switched to vegan."])
def test_diet_changes_in_chat_ask_for_confirmation(text):
    headers = _user([])
    _say(headers, text)
    assert _profile(headers)["dietary_preferences"] == []
    assert len(client.get("/api/twin/evolution/pending", headers=headers).json()) == 1
