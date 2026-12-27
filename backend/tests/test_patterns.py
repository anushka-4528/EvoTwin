"""Recurring-pattern promotion: a temporary state reported on 3 different days
within 14 days is proposed as a long-term pattern, which the user must confirm."""

import asyncio
import uuid

import pytest
from fastapi.testclient import TestClient

from app.core import clock
from app.core.crypto import is_encrypted
from app.database.connection import get_raw_db
from app.main import app
from app.services.pattern_service import PATTERN_CATEGORY, state_keys
from app.services.vector_service import SENSITIVE_CATEGORIES, VectorMemoryService

client = TestClient(app)


@pytest.fixture(autouse=True)
def reset_clock():
    clock.reset()
    yield
    clock.reset()


def _user(health_consent: str = "Yes") -> dict[str, str]:
    email = f"pattern-{uuid.uuid4().hex}@example.com"
    token = client.post("/api/auth/register", json={"email": email, "password": "secret123", "full_name": "Pat"}).json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    response = client.post("/api/auth/onboarding", headers=headers, json={
        "full_name": "Pat", "age": 33, "gender": "Female", "goals": ["More energy"], "activity_level": "low",
        "dietary_preferences": [], "sleep_hours": 6, "exercise_preferences": [], "preferred_activities": ["Walking"],
        "avoided_activities": [], "health_consent": health_consent,
    })
    assert response.status_code == 200, response.text
    return headers


def _say(headers: dict[str, str], day: int, text: str = "I'm so exhausted today.") -> dict:
    clock.set_offset_days(day)
    session = client.post("/api/chat/sessions", headers=headers, json={"title": f"day {day}"}).json()["id"]
    response = client.post(f"/api/chat/sessions/{session}/messages", headers=headers, json={"content": text})
    assert response.status_code == 200, response.text
    return response.json()


def _proposal(answer: dict):
    pending = (answer.get("memory_evolution") or {}).get("pending_change")
    return pending if pending and pending.get("category") == PATTERN_CATEGORY else None


def _patterns(headers) -> list[str]:
    twin = client.get("/api/twin", headers=headers).json()
    return [m["content"] for m in twin["long_term_memories"] if m["category"] == PATTERN_CATEGORY]


def test_state_detection():
    assert state_keys("I'm completely exhausted today") == ["fatigue"]
    assert state_keys("I've got a headache again") == ["headache"]
    assert state_keys("What should I eat?") == []


def test_three_different_days_trigger_a_proposal_and_confirming_saves_it():
    headers = _user()
    assert _proposal(_say(headers, 0)) is None
    assert _proposal(_say(headers, 1)) is None
    proposal = _proposal(_say(headers, 3))
    assert proposal and proposal["value"] == "Often reports feeling tired or exhausted"
    assert "3 different days" in proposal["reason"]
    assert _patterns(headers) == []  # nothing saved before the user confirms

    pending = client.get("/api/twin/evolution/pending", headers=headers).json()
    assert [p["id"] for p in pending] == [proposal["id"]]
    assert client.post(f"/api/twin/evolution/{proposal['id']}/confirm", headers=headers).json()["status"] == "confirmed"
    assert _patterns(headers) == ["Often reports feeling tired or exhausted"]

    # Already long-term: further reports do not propose it again.
    assert _proposal(_say(headers, 4)) is None


def test_two_days_do_not_make_a_pattern():
    headers = _user()
    for day in (0, 2):
        assert _proposal(_say(headers, day, "I have a headache today.")) is None
    assert client.get("/api/twin/evolution/pending", headers=headers).json() == []
    assert _patterns(headers) == []


def test_three_mentions_on_the_same_day_count_once():
    headers = _user()
    user_id = client.get("/api/auth/me", headers=headers).json()["id"]
    for _ in range(3):
        assert _proposal(_say(headers, 0)) is None

    async def observations():
        return [o async for o in get_raw_db().state_observations.find({"user_id": user_id})]

    assert len(asyncio.run(observations())) == 1
    assert client.get("/api/twin/evolution/pending", headers=headers).json() == []


def test_declined_proposal_is_not_asked_again_straight_away():
    headers = _user()
    for day in (0, 1):
        _say(headers, day)
    proposal = _proposal(_say(headers, 2))
    assert proposal
    assert client.post(f"/api/twin/evolution/{proposal['id']}/reject", headers=headers).json()["status"] == "rejected"

    # The days before the decline no longer count: one more day is not enough...
    assert _proposal(_say(headers, 3)) is None
    assert _proposal(_say(headers, 4)) is None
    # ...but three new days after the decline are fresh evidence.
    assert _proposal(_say(headers, 5)) is not None


def test_days_outside_the_window_do_not_count():
    headers = _user()
    for day in (0, 10):
        _say(headers, day)
    assert _proposal(_say(headers, 20)) is None  # day 0 is outside the 14-day window


def test_no_recording_without_health_consent():
    headers = _user(health_consent="No")
    for day in (0, 1, 2):
        assert _proposal(_say(headers, day)) is None


def test_patterns_are_health_data(monkeypatch):
    headers = _user()
    for day in (0, 1):
        _say(headers, day)
    proposal = _proposal(_say(headers, 2))
    client.post(f"/api/twin/evolution/{proposal['id']}/confirm", headers=headers)

    async def raw_docs():
        db = get_raw_db()
        observations = [o async for o in db.state_observations.find({})]
        patterns = [m async for m in db.memories.find({"category": PATTERN_CATEGORY})]
        events = [e async for e in db.twin_history.find({"category": PATTERN_CATEGORY, "event_type": "evolution_proposed"})]
        return observations, patterns, events

    observations, patterns, events = asyncio.run(raw_docs())
    assert observations and all(is_encrypted(o["state_key"]) for o in observations)
    assert patterns and all(is_encrypted(m["content"]) for m in patterns)
    assert events and all(is_encrypted(e["new_value"]) and is_encrypted(e.get("pattern_key") or e["proposal"]) for e in events)

    # Never written to ChromaDB.
    assert PATTERN_CATEGORY in SENSITIVE_CATEGORIES
    service, calls = VectorMemoryService(), []
    service._collection = type("Collection", (), {"upsert": lambda self, **kw: calls.append("upsert"),
                                                  "delete": lambda self, **kw: calls.append("delete")})()
    service._embedding_function = lambda texts: [[0.0]]
    assert service.upsert_memory({"id": "m1", "user_id": "u1", "category": PATTERN_CATEGORY, "content": "Often tired"}) is True
    assert "upsert" not in calls

    # The ACCM uses it for a related question, and a negative rating never weakens it.
    clock.set_offset_days(3)
    session = client.post("/api/chat/sessions", headers=headers, json={"title": "later"}).json()["id"]
    answer = client.post(f"/api/chat/sessions/{session}/messages", headers=headers,
                         json={"content": "How can I sleep better and have more energy?"}).json()
    used = [c for c in answer["context_used"] if c.get("key") == PATTERN_CATEGORY]
    assert used and used[0]["section"] == "Medical context"
    importance_before = asyncio.run(raw_docs())[1][0]["importance"]
    client.post(f"/api/chat/sessions/{session}/feedback", headers=headers,
                json={"rating": "not_helpful", "message_id": answer["message"]["id"]})
    assert asyncio.run(raw_docs())[1][0]["importance"] == importance_before


def test_withdrawing_health_consent_purges_patterns(monkeypatch):
    # As in the other consent tests: the vector index is off under tests, so report removal as done.
    monkeypatch.setattr("app.services.memory_service.vector_memory_service.delete_memory", lambda _: True)
    headers = _user()
    user_id = client.get("/api/auth/me", headers=headers).json()["id"]
    for day in (0, 1):
        _say(headers, day)
    proposal = _proposal(_say(headers, 2))
    client.post(f"/api/twin/evolution/{proposal['id']}/confirm", headers=headers)
    assert _patterns(headers)

    async def observations():
        return [o async for o in get_raw_db().state_observations.find({"user_id": user_id})]

    assert asyncio.run(observations())
    assert client.put("/api/auth/me", headers=headers, json={"health_consent": "No"}).status_code == 200
    assert _patterns(headers) == []
    assert asyncio.run(observations()) == []
