from typing import Any
import uuid

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_register_and_login_flow():
    payload = {"email": "demo@example.com", "password": "secret123", "full_name": "Demo User"}
    register = client.post("/api/auth/register", json=payload)
    assert register.status_code == 200, register.text
    token = register.json()["access_token"]
    assert token

    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["email"] == "demo@example.com"


def test_health_log_and_wellness_summary():
    payload = {"email": "wellness@example.com", "password": "secret123", "full_name": "Wellness User"}
    register = client.post("/api/auth/register", json=payload)
    token = register.json()["access_token"]

    log = client.post(
        "/api/health/logs",
        json={"sleep_hours": 7.5, "steps": 9000, "hydration_liters": 2.5, "nutrition_score": 80, "stress_level": 35},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert log.status_code == 200, log.text
    summary = client.get("/api/health/summary", headers={"Authorization": f"Bearer {token}"})
    assert summary.status_code == 200
    assert summary.json()["average_index"] >= 0


def test_chat_ai_flow(monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setenv("DEMO_MODE", "false")
    get_settings.cache_clear()
    payload = {"email": "chat@example.com", "password": "secret123", "full_name": "Chat User"}
    register = client.post("/api/auth/register", json=payload)
    token = register.json()["access_token"]

    session = client.post("/api/chat/sessions", json={"title": "AI conversation"}, headers={"Authorization": f"Bearer {token}"})
    assert session.status_code == 200
    session_id = session.json()["id"]

    async def fake_generate(system_prompt, user_prompt):
        assert "morning exercise" in user_prompt
        return {
            "response_text": "A later morning activity can fit your college schedule.",
            "personalized_observations": ["You mentioned a college schedule."],
            "recommendations": ["Try a short walk after class."],
            "rationale": "The suggestion is matched to your schedule context.",
            "evidence_sources": [],
            "uncertainty": "Your exact schedule may vary.",
            "safety_notice": "This is educational wellness guidance.",
            "follow_up_question": None,
        }

    monkeypatch.setattr("app.api.chat.generate_gemini_response", fake_generate)
    resp = client.post(f"/api/chat/sessions/{session_id}/messages", json={"content": "I have morning exercise issues due to college."}, headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["response_text"] == "A later morning activity can fit your college schedule."
    assert "Walking" not in body["response_text"]

    conversation = client.get(f"/api/chat/sessions/{session_id}", headers={"Authorization": f"Bearer {token}"})
    assert conversation.status_code == 200
    messages = conversation.json()["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant"]
    assert messages[0]["content"] == "I have morning exercise issues due to college."
    assert messages[1]["content"] == body["response_text"]


def test_chat_ai_configuration_and_unavailable_errors(monkeypatch):
    from app.core.config import get_settings
    from app.services.gemini_service import GeminiConfigurationError, GeminiUnavailableError

    monkeypatch.setenv("DEMO_MODE", "false")
    get_settings.cache_clear()
    payload = {"email": f"chat-errors-{uuid.uuid4().hex}@example.com", "password": "secret123", "full_name": "Chat Error User"}
    register = client.post("/api/auth/register", json=payload)
    token = register.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    session = client.post("/api/chat/sessions", headers=headers, json={"title": "AI error test"})
    session_id = session.json()["id"]

    async def missing_configuration(system_prompt, user_prompt):
        raise GeminiConfigurationError("missing key")

    monkeypatch.setattr("app.api.chat.generate_gemini_response", missing_configuration)
    response = client.post(
        f"/api/chat/sessions/{session_id}/messages",
        headers=headers,
        json={"content": "I want to lose weight"},
    )
    assert response.status_code == 503
    assert "GEMINI_API_KEY" in response.json()["detail"]

    conversation = client.get(f"/api/chat/sessions/{session_id}", headers=headers)
    assert conversation.status_code == 200
    assert [message["role"] for message in conversation.json()["messages"]] == ["user"]

    async def unavailable(system_prompt, user_prompt):
        raise GeminiUnavailableError("temporarily unavailable")

    monkeypatch.setattr("app.api.chat.generate_gemini_response", unavailable)
    response = client.post(
        f"/api/chat/sessions/{session_id}/messages",
        headers=headers,
        json={"content": "Help me plan a routine"},
    )
    assert response.status_code == 502
    assert "temporarily unavailable" in response.json()["detail"]


def test_chat_runs_atee_on_explicit_user_message(monkeypatch):
    email = f"chat-atee-{uuid.uuid4().hex}@example.com"
    register = client.post("/api/auth/register", json={
        "email": email,
        "password": "secret123",
        "full_name": "Chat ATEE User",
    })
    assert register.status_code == 200, register.text
    headers = {"Authorization": f"Bearer {register.json()['access_token']}"}
    session = client.post("/api/chat/sessions", headers=headers, json={"title": "Preference update"})
    assert session.status_code == 200, session.text

    async def fake_generate(system_prompt, user_prompt):
        return {
            "response_text": "I’ll take your activity preference into account.",
            "personalized_observations": [],
            "recommendations": [],
            "rationale": "The response follows the user’s message.",
            "evidence_sources": [],
            "uncertainty": "Your preferences may change.",
            "safety_notice": "Educational wellness guidance, not medical advice.",
            "follow_up_question": None,
        }

    monkeypatch.setattr("app.api.chat.generate_gemini_response", fake_generate)
    response = client.post(
        f"/api/chat/sessions/{session.json()['id']}/messages",
        headers=headers,
        json={"content": "I prefer cycling."},
    )
    assert response.status_code == 200, response.text
    evolution = response.json()["memory_evolution"]
    assert evolution["classification"] == "preference_correction"
    assert evolution["applied_changes"] == [{"category": "preferred_activities", "activity": "Cycling"}]

    profile = client.get("/api/auth/me", headers=headers).json()
    assert profile["preferred_activities"] == ["Cycling"]
    memories = client.get("/api/memory", headers=headers).json()
    assert any(item["content"] == "Cycling" for item in memories)


def test_full_digital_twin_onboarding_memory_and_feedback_flow(monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setenv("DEMO_MODE", "false")
    monkeypatch.setattr("app.services.memory_service.vector_memory_service.delete_memory", lambda _: True)
    get_settings.cache_clear()
    async def fake_generate(system_prompt, user_prompt):
        if "What exercise should I do today?" in user_prompt:
            return {
                "response_text": "Walking is a comfortable option for your profile.",
                "personalized_observations": ["Walking is one of your preferred activities."],
                "recommendations": ["Start with a short walking session."],
                "rationale": "This uses your preferred activity and avoids your avoided activity.",
                "evidence_sources": [],
                "uncertainty": "Adjust duration to your comfort.",
                "safety_notice": "Educational wellness guidance, not medical advice.",
                "follow_up_question": None,
            }
        if "What meals fit my diet?" in user_prompt:
            return {
                "response_text": "You can choose vegetarian meals that fit your preferences.",
                "personalized_observations": ["Your profile lists vegetarian dietary preferences."],
                "recommendations": ["Try a balanced vegetarian bowl."],
                "rationale": "The suggestion reflects your dietary profile.",
                "evidence_sources": [],
                "uncertainty": "Individual nutritional needs vary.",
                "safety_notice": "Educational wellness guidance, not medical advice.",
                "follow_up_question": None,
            }
        return {
            "response_text": "A personalized suggestion based on your actual wellness profile.",
            "personalized_observations": [],
            "recommendations": [],
            "rationale": "The response uses supplied context.",
            "evidence_sources": [],
            "uncertainty": "Individual needs vary.",
            "safety_notice": "Educational wellness guidance, not medical advice.",
            "follow_up_question": None,
        }

    monkeypatch.setattr("app.api.chat.generate_gemini_response", fake_generate)
    email = f"flow-{uuid.uuid4().hex}@example.com"
    register = client.post("/api/auth/register", json={
        "email": email,
        "password": "initial-secret",
        "full_name": "Flow Test User",
    })
    assert register.status_code == 200, register.text
    token = register.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    assert register.json()["user"]["onboarding_completed"] is False

    incomplete_onboarding = client.post("/api/auth/onboarding", headers=headers, json={
        "full_name": "Flow Test User",
        "age": 29,
        "gender": "Prefer not to say",
        "goals": ["Improve fitness"],
        "activity_level": "moderate",
        "lifestyle_summary": "Busy work and study schedule",
    })
    assert incomplete_onboarding.status_code == 422

    onboarding = client.post("/api/auth/onboarding", headers=headers, json={
        "full_name": "Flow Test User",
        "age": 29,
        "gender": "Prefer not to say",
        "goals": ["Improve fitness"],
        "activity_level": "moderate",
        "lifestyle_summary": "Busy work and study schedule",
        "dietary_preferences": ["Vegetarian"],
        "sleep_hours": 7.5,
        "sleep_quality": "Good",
        "diet_type": "Vegetarian",
        "exercise_preferences": ["Cycling"],
        "preferred_activities": ["Walking"],
        "avoided_activities": ["Running"],
        "health_consent": "Yes",
        "health_history": "Sensitive history",
        "health_conditions": ["Asthma"],
        "health_measurements_consent": "Yes",
        "blood_pressure_systolic": 118,
        "blood_pressure_diastolic": 76,
        "heart_rate": 68,
        "blood_glucose": 92,
        "allergies": ["Peanuts"],
        "medications_status": "Yes",
        "medications_details": "Daily medication",
    })
    assert onboarding.status_code == 200, onboarding.text
    assert onboarding.json()["onboarding_completed"] is True

    twin = client.get("/api/twin", headers=headers)
    assert twin.status_code == 200, twin.text
    twin_body = twin.json()
    assert twin_body["profile"]["activity_level"] == "moderate"
    assert any(memory["category"] == "preferred_activity" for memory in twin_body["long_term_memories"])
    assert twin_body["profile"]["blood_pressure_systolic"] == 118
    assert twin_body["profile"]["health_conditions"] == ["Asthma"]
    memory_categories = {memory["category"] for memory in twin_body["long_term_memories"]}
    assert {"personal_information", "health_condition", "health_measurement", "allergy", "medication"} <= memory_categories

    dashboard = client.get("/api/dashboard/summary", headers=headers)
    assert dashboard.status_code == 200, dashboard.text
    assert dashboard.json()["goals"] == ["Improve fitness"]

    session = client.post("/api/chat/sessions", headers=headers, json={"title": "Exercise ideas"})
    assert session.status_code == 200, session.text
    session_id = session.json()["id"]
    response = client.post(
        f"/api/chat/sessions/{session_id}/messages",
        headers=headers,
        json={"content": "What exercise should I do today?"},
    )
    assert response.status_code == 200, response.text
    answer = response.json()
    assert "Walking" in answer["response_text"]
    context_labels = {item["label"] for item in answer["context_used"]}
    assert "Preferred activities" in context_labels
    assert "Dietary preferences" not in context_labels

    feedback = client.post(
        f"/api/chat/sessions/{session_id}/feedback",
        headers=headers,
        json={"rating": "not_helpful", "correction": "I don't like yoga either. I prefer cycling."},
    )
    assert feedback.status_code == 200, feedback.text
    evolved_twin = client.get("/api/twin", headers=headers).json()
    assert "Yoga" in evolved_twin["profile"]["avoided_activities"]
    assert "Yoga" not in evolved_twin["profile"]["preferred_activities"]
    assert "Cycling" in evolved_twin["profile"]["preferred_activities"]

    conflicting_preference = client.post(
        f"/api/chat/sessions/{session_id}/feedback",
        headers=headers,
        json={"rating": "not_helpful", "correction": "I prefer running."},
    ).json()
    activity_proposal = conflicting_preference["pending_change"]
    assert activity_proposal["category"] == "preferred_activities"
    assert "Running" in client.get("/api/twin", headers=headers).json()["profile"]["avoided_activities"]
    activity_confirmation = client.post(
        f"/api/twin/evolution/{activity_proposal['id']}/confirm",
        headers=headers,
    )
    assert activity_confirmation.status_code == 200
    evolved_twin = client.get("/api/twin", headers=headers).json()
    assert "Running" in evolved_twin["profile"]["preferred_activities"]
    assert "Running" not in evolved_twin["profile"]["avoided_activities"]
    assert not any(
        memory["category"] == "avoided_activity" and memory["content"] == "Running"
        for memory in evolved_twin["long_term_memories"]
    )

    temporary_feedback = client.post(
        f"/api/chat/sessions/{session_id}/feedback",
        headers=headers,
        json={"rating": "not_helpful", "correction": "I have a headache today."},
    )
    assert temporary_feedback.json()["memory_type"] == "session"
    assert len(client.get("/api/memory?memory_type=session", headers=headers).json()) == 1
    repeated_temporary_feedback = client.post(
        f"/api/chat/sessions/{session_id}/feedback",
        headers=headers,
        json={"rating": "not_helpful", "correction": "I have a headache today."},
    )
    assert repeated_temporary_feedback.status_code == 200
    assert len(client.get("/api/memory?memory_type=session", headers=headers).json()) == 1

    irrelevant_feedback = client.post(
        f"/api/chat/sessions/{session_id}/feedback",
        headers=headers,
        json={"rating": "not_helpful", "correction": "That recommendation was irrelevant."},
    )
    assert irrelevant_feedback.json()["classification"] == "general_feedback"
    assert len(client.get("/api/memory?memory_type=session", headers=headers).json()) == 1

    diet_proposal = client.post(
        f"/api/chat/sessions/{session_id}/feedback",
        headers=headers,
        json={"rating": "not_helpful", "correction": "I no longer eat dairy."},
    )
    pending_change = diet_proposal.json()["pending_change"]
    assert pending_change["value"] == "Avoid dairy"
    assert any(
        item["id"] == pending_change["id"]
        for item in client.get("/api/twin/evolution/pending", headers=headers).json()
    )
    before_confirmation = client.get("/api/twin", headers=headers).json()
    assert "Avoid dairy" not in before_confirmation["profile"]["dietary_preferences"]
    confirmed = client.post(
        f"/api/twin/evolution/{pending_change['id']}/confirm",
        headers=headers,
    )
    assert confirmed.status_code == 200
    after_confirmation = client.get("/api/twin", headers=headers).json()
    assert "Avoid dairy" in after_confirmation["profile"]["dietary_preferences"]
    follow_up_session = client.post(
        "/api/chat/sessions",
        headers=headers,
        json={"title": "Diet follow-up"},
    ).json()
    follow_up = client.post(
        f"/api/chat/sessions/{follow_up_session['id']}/messages",
        headers=headers,
        json={"content": "What meals fit my diet?"},
    )
    assert follow_up.status_code == 200
    assert any(
        "Avoid dairy" in item["value"]
        for item in follow_up.json()["context_used"]
        if item["label"] == "Dietary preferences"
    )
    rejected_proposal = client.post(
        f"/api/chat/sessions/{session_id}/feedback",
        headers=headers,
        json={"rating": "not_helpful", "correction": "I switched to vegan."},
    ).json()["pending_change"]
    rejected = client.post(
        f"/api/twin/evolution/{rejected_proposal['id']}/reject",
        headers=headers,
    )
    assert rejected.status_code == 200
    assert "Vegan" not in client.get("/api/twin", headers=headers).json()["profile"]["dietary_preferences"]

    allergy_proposal = client.post(
        f"/api/chat/sessions/{session_id}/feedback",
        headers=headers,
        json={"rating": "not_helpful", "correction": "I'm not allergic to Peanuts anymore."},
    ).json()["pending_change"]
    assert "Peanuts" in client.get("/api/twin", headers=headers).json()["profile"]["allergies"]
    allergy_confirmed = client.post(
        f"/api/twin/evolution/{allergy_proposal['id']}/confirm",
        headers=headers,
    )
    assert allergy_confirmed.status_code == 200
    assert "Peanuts" not in client.get("/api/twin", headers=headers).json()["profile"]["allergies"]

    session_memory = client.post("/api/memory", headers=headers, json={
        "category": "mood",
        "content": "Feeling low energy today",
        "memory_type": "session",
    })
    assert session_memory.status_code == 200, session_memory.text
    assert len(client.get("/api/twin", headers=headers).json()["session_memories"]) == 2
    cleared = client.delete("/api/memory/session", headers=headers)
    assert cleared.status_code == 200, cleared.text
    assert client.get("/api/twin", headers=headers).json()["session_memories"] == []

    password_change = client.post("/api/auth/change-password", headers=headers, json={
        "current_password": "initial-secret",
        "new_password": "updated-secret",
    })
    assert password_change.status_code == 200, password_change.text
    login = client.post("/api/auth/login", json={"email": email, "password": "updated-secret"})
    assert login.status_code == 200, login.text

    declined_health = client.post("/api/auth/onboarding", headers=headers, json={
        "full_name": "Flow Test User",
        "age": 29,
        "gender": "Female",
        "goals": ["Improve fitness"],
        "activity_level": "moderate",
        "dietary_preferences": [],
        "sleep_hours": 8,
        "exercise_preferences": [],
        "preferred_activities": [],
        "avoided_activities": [],
        "health_consent": "No",
        "health_conditions": ["Diabetes"],
        "health_history": "Sensitive test value",
        "health_measurements_consent": "No",
        "blood_pressure_systolic": 122,
        "heart_rate": 80,
        "medications_status": "No",
        "medications_details": "Sensitive medication value",
        "women_health_consent": "No",
        "menstrual_cycle": "Regular",
        "women_health_conditions": ["PCOS"],
    })
    assert declined_health.status_code == 200, declined_health.text
    assert declined_health.json()["health_conditions"] == []
    assert declined_health.json()["health_history"] is None
    assert declined_health.json()["blood_pressure_systolic"] is None
    assert declined_health.json()["medications_details"] is None
    assert declined_health.json()["menstrual_cycle"] is None
    declined_twin = client.get("/api/twin", headers=headers).json()
    active_categories = {memory["category"] for memory in declined_twin["long_term_memories"]}
    assert not {"health_condition", "health_measurement", "women_health"} & active_categories


def test_profile_edits_sync_memories_and_revoke_sensitive_information(monkeypatch):
    monkeypatch.setattr("app.services.memory_service.vector_memory_service.delete_memory", lambda _: True)
    email = f"profile-sync-{uuid.uuid4().hex}@example.com"
    register = client.post("/api/auth/register", json={
        "email": email,
        "password": "initial-secret",
        "full_name": "Profile Test User",
    })
    assert register.status_code == 200, register.text
    headers = {"Authorization": f"Bearer {register.json()['access_token']}"}

    onboarding = client.post("/api/auth/onboarding", headers=headers, json={
        "full_name": "Profile Test User",
        "age": 31,
        "gender": "Prefer not to say",
        "goals": ["Build stamina"],
        "activity_level": "moderate",
        "dietary_preferences": ["Vegetarian"],
        "sleep_hours": 7,
        "exercise_preferences": ["Cycling"],
        "preferred_activities": ["Walking"],
        "avoided_activities": [],
        "health_consent": "Yes",
        "health_conditions": ["Asthma"],
        "health_history": "Asthma history",
    })
    assert onboarding.status_code == 200, onboarding.text

    edited = client.put("/api/auth/me", headers=headers, json={
        "goals": ["Improve endurance"],
        "dietary_preferences": ["Vegan"],
        "health_history": "Updated health history",
    })
    assert edited.status_code == 200, edited.text
    twin = client.get("/api/twin", headers=headers).json()
    active_memories = twin["long_term_memories"]
    assert any(item["category"] == "goal" and item["content"] == "Improve endurance" for item in active_memories)
    assert not any(item["category"] == "goal" and item["content"] == "Build stamina" for item in active_memories)
    assert any(item["category"] == "dietary_preference" and item["content"] == "Vegan" for item in active_memories)
    assert not any(item["category"] == "dietary_preference" and item["content"] == "Vegetarian" for item in active_memories)
    assert any(item["category"] == "health_history" and item["content"] == "Updated health history" for item in active_memories)

    revoked = client.put("/api/auth/me", headers=headers, json={"health_consent": "No"})
    assert revoked.status_code == 200, revoked.text
    assert revoked.json()["health_history"] is None
    assert revoked.json()["health_conditions"] == []
    remaining = client.get("/api/twin", headers=headers).json()["long_term_memories"]
    assert not any(item["category"] in {"health_history", "health_condition"} for item in remaining)

    denied = client.put("/api/auth/me", headers=headers, json={"health_history": "Not consented"})
    assert denied.status_code == 400


def test_consent_revocation_fails_closed_when_vector_cleanup_fails(monkeypatch):
    monkeypatch.setattr("app.services.memory_service.vector_memory_service.delete_memory", lambda _: False)
    email = f"consent-failure-{uuid.uuid4().hex}@example.com"
    register = client.post("/api/auth/register", json={
        "email": email,
        "password": "initial-secret",
        "full_name": "Consent Test User",
    })
    assert register.status_code == 200, register.text
    headers = {"Authorization": f"Bearer {register.json()['access_token']}"}

    onboarding = client.post("/api/auth/onboarding", headers=headers, json={
        "full_name": "Consent Test User",
        "age": 31,
        "gender": "Prefer not to say",
        "goals": ["Build stamina"],
        "activity_level": "moderate",
        "dietary_preferences": [],
        "sleep_hours": 7,
        "exercise_preferences": [],
        "preferred_activities": [],
        "avoided_activities": [],
        "health_consent": "Yes",
        "health_history": "Sensitive history",
    })
    assert onboarding.status_code == 200, onboarding.text

    revoked = client.put("/api/auth/me", headers=headers, json={"health_consent": "No"})
    assert revoked.status_code == 503
    current = client.get("/api/auth/me", headers=headers).json()
    assert current["health_consent"] == "Yes"
    assert current["health_history"] == "Sensitive history"


def test_research_evaluation_endpoint_reports_only_existing_run(monkeypatch, tmp_path):
    import json
    from app.api import research

    email = f"research-{uuid.uuid4().hex}@example.com"
    register = client.post("/api/auth/register", json={
        "email": email,
        "password": "initial-secret",
        "full_name": "Research Test User",
    })
    headers = {"Authorization": f"Bearer {register.json()['access_token']}"}

    actual_report = client.get("/api/research/evaluation", headers=headers)
    assert actual_report.status_code == 200
    assert actual_report.json()["status"] == "completed"
    assert actual_report.json()["report"]["retrieval_comparison"]["evotwin_accm"]["precision_at_3"] == 0.4167

    report_path = tmp_path / "evaluation_report.json"
    monkeypatch.setattr(research, "EVALUATION_REPORT_PATH", report_path)
    not_run = client.get("/api/research/evaluation", headers=headers)
    assert not_run.status_code == 200
    assert not_run.json()["status"] == "not_run"
    assert not_run.json()["report"] is None

    expected_report = {"retrieval_comparison": {"evotwin_accm": {"precision_at_3": 0.5}}}
    report_path.write_text(json.dumps(expected_report), encoding="utf-8")
    completed = client.get("/api/research/evaluation", headers=headers)
    assert completed.json()["status"] == "completed"
    assert completed.json()["report"] == expected_report
