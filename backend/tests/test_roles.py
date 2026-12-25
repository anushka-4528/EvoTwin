"""Administrator, researcher and support use cases, and research privacy rules."""

import json
import uuid

from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import app

client = TestClient(app)


def _register(name: str = "user") -> tuple[str, dict[str, str], str]:
    email = f"{name}-{uuid.uuid4().hex}@example.com"
    response = client.post("/api/auth/register", json={"email": email, "password": "secret123", "full_name": name.title()})
    assert response.status_code == 200, response.text
    body = response.json()
    return body["user"]["id"], {"Authorization": f"Bearer {body['access_token']}"}, email


def _admin(monkeypatch) -> tuple[str, dict[str, str]]:
    email = f"admin-{uuid.uuid4().hex}@example.com"
    monkeypatch.setattr(get_settings(), "admin_emails", email)
    response = client.post("/api/auth/register", json={"email": email, "password": "secret123", "full_name": "Admin"})
    assert response.json()["user"]["role"] == "admin"
    return response.json()["user"]["id"], {"Authorization": f"Bearer {response.json()['access_token']}"}


def test_regular_users_cannot_reach_role_areas():
    _, headers, _ = _register()
    for path in ("/api/admin/users", "/api/admin/stats", "/api/research/effectiveness", "/api/research/export", "/api/support/status"):
        assert client.get(path, headers=headers).status_code == 403, path


def test_admin_manages_roles_and_disables_accounts(monkeypatch):
    admin_id, admin = _admin(monkeypatch)
    user_id, user_headers, user_email = _register("member")

    listing = client.get("/api/admin/users", headers=admin).json()
    account = next(u for u in listing["users"] if u["id"] == user_id)
    assert set(account) >= {"email", "role", "disabled"} and "allergies" not in account

    promoted = client.patch(f"/api/admin/users/{user_id}", headers=admin, json={"role": "researcher"})
    assert promoted.status_code == 200 and promoted.json()["role"] == "researcher"
    assert client.get("/api/research/effectiveness", headers=user_headers).status_code == 200

    assert client.patch(f"/api/admin/users/{admin_id}", headers=admin, json={"role": "user"}).status_code == 400

    assert client.patch(f"/api/admin/users/{user_id}", headers=admin, json={"disabled": True}).status_code == 200
    assert client.get("/api/auth/me", headers=user_headers).status_code == 403
    assert client.post("/api/auth/login", json={"email": user_email, "password": "secret123"}).status_code == 403

    actions = [entry["action"] for entry in client.get("/api/admin/audit", headers=admin).json()["entries"]]
    assert actions.count("user_updated") >= 2

    stats = client.get("/api/admin/stats", headers=admin).json()
    assert stats["users"]["total"] >= 2 and "performance" in stats
    compliance = client.get("/api/admin/compliance", headers=admin).json()
    assert compliance["vector_index"]["sensitive_categories_indexed"] is False


def test_support_status_and_events(monkeypatch):
    _, admin = _admin(monkeypatch)
    support_id, support, _ = _register("support")
    client.patch(f"/api/admin/users/{support_id}", headers=admin, json={"role": "support"})
    status = client.get("/api/support/status", headers=support)
    assert status.status_code == 200
    assert {"database", "vector_db", "llm", "knowledge_base"} <= set(status.json())
    client.post("/api/auth/login", json={"email": "nobody@example.com", "password": "wrong-password"})
    events = client.get("/api/support/events", headers=support).json()["events"]
    assert any(event["source"] == "auth" for event in events)
    assert client.get("/api/admin/users", headers=support).status_code == 403


def _participant(consent: bool) -> str:
    user_id, headers, _ = _register("participant")
    client.post("/api/auth/onboarding", headers=headers, json={
        "full_name": "Participant", "age": 34, "gender": "Female", "goals": ["Sleep better"], "activity_level": "low",
        "dietary_preferences": [], "sleep_hours": 6, "exercise_preferences": [], "preferred_activities": ["Walking"],
        "avoided_activities": [], "health_consent": "Yes", "allergies": ["Peanuts"],
    })
    client.put("/api/auth/me", headers=headers, json={"research_consent": consent})
    session = client.post("/api/chat/sessions", headers=headers, json={"title": "t"}).json()["id"]
    answer = client.post(f"/api/chat/sessions/{session}/messages", headers=headers, json={"content": "How can I sleep better?"}).json()
    client.post(f"/api/chat/sessions/{session}/feedback", headers=headers,
                json={"rating": "helpful", "message_id": answer["message"]["id"], "correction": "Keep answers shorter"})
    return user_id


def test_research_export_is_anonymized_and_consent_gated(monkeypatch):
    _, admin = _admin(monkeypatch)
    researcher_id, researcher, _ = _register("researcher")
    client.patch(f"/api/admin/users/{researcher_id}", headers=admin, json={"role": "researcher"})

    excluded = _participant(consent=False)
    included = [_participant(consent=True) for _ in range(5)]

    effectiveness = client.get("/api/research/effectiveness", headers=researcher).json()
    assert effectiveness["cohort_size"] >= 5 and effectiveness["breakdowns"] is not None

    export = client.get("/api/research/export", headers=researcher)
    assert export.status_code == 200
    body = export.json()
    text = json.dumps(body, default=str)
    for user_id in [excluded, *included]:
        assert user_id not in text
    assert "@example.com" not in text and "Peanuts" not in text and "sleep better" not in text.lower()
    record = body["records"][0]
    assert record["participant"].startswith("p_") and record["age_band"] == "30-39"
    assert record["rating"] == "helpful" and record["context_keys"]

    csv_export = client.get("/api/research/export?format=csv", headers=researcher)
    assert csv_export.status_code == 200 and csv_export.text.startswith("participant,")
    audit = client.get("/api/admin/audit", headers=admin)
    assert audit.status_code == 200, audit.text
    assert "research_export" in [entry["action"] for entry in audit.json()["entries"]]


def test_chat_messages_teach_the_twin_but_questions_do_not():
    _, headers, _ = _register("learner")
    session = client.post("/api/chat/sessions", headers=headers, json={"title": "t"}).json()["id"]
    question = client.post(f"/api/chat/sessions/{session}/messages", headers=headers, json={"content": "What should I eat today?"}).json()
    assert question["memory_evolution"] is None
    statement = client.post(f"/api/chat/sessions/{session}/messages", headers=headers,
                            json={"content": "I hate running and I prefer swimming. Any workout ideas?"}).json()
    assert statement["memory_evolution"]["applied_changes"]
    assert statement["confidence_score"] is not None
    twin = client.get("/api/twin", headers=headers).json()
    assert "Swimming" in twin["profile"]["preferred_activities"]
    assert "Running" in twin["profile"]["avoided_activities"]
