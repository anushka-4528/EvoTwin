"""Tests for the EvoHealthTwin additions: ACCM, twin-aware RPE and ATEE."""

import uuid
from datetime import datetime, timedelta

from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import app
from app.services.accm import construct_context
from app.services.atee import analyse_feedback, classify_and_score
from app.services.rpe import build_responsible_prompt, detect_red_flags

NOW = datetime(2026, 12, 1, 12, 0)

USER = {
    "goals": ["Improve fitness"],
    "activity_level": "moderate",
    "preferred_activities": ["Walking", "Yoga"],
    "avoided_activities": ["Running"],
    "dietary_preferences": ["Vegetarian"],
    "sleep_hours": 6,
    "health_consent": "Yes",
    "health_conditions": ["Asthma"],
    "allergies": ["Peanuts"],
    "updated_at": NOW - timedelta(days=30),
}


def _labels(profile):
    return {item.label for item in profile.selected}


# ------------------------------------------------------------------ ACCM ---

def test_accm_selects_only_query_relevant_context():
    activity = construct_context("What exercise should I do today?", USER, now=NOW)
    assert {"Preferred activities", "Activities to avoid", "Health conditions"} <= _labels(activity)
    assert "Dietary preferences" not in _labels(activity)
    assert "Allergies" not in _labels(activity)

    food = construct_context("What should I eat for dinner?", USER, now=NOW)
    assert {"Allergies", "Dietary preferences"} <= _labels(food)
    assert "Preferred activities" not in _labels(food)
    assert any("not relevant" in item["reason"] for item in food.excluded)


def test_accm_safety_critical_items_are_marked():
    profile = construct_context("What should I eat?", USER, now=NOW)
    allergy = next(item for item in profile.selected if item.label == "Allergies")
    assert allergy.relevance == 1.0
    assert "safety-relevant" in allergy.reason


def test_accm_resolves_conflicts_in_favour_of_newer_feedback():
    memories = [{"id": "m1", "category": "avoided_activities", "content": "Yoga", "memory_type": "long_term",
                 "source": "assistant_feedback", "confidence": 0.9, "importance": 0.85, "updated_at": NOW - timedelta(days=1)}]
    profile = construct_context("Suggest a workout", USER, long_term_memories=memories, now=NOW)
    assert profile.values_for("preferred_activities") == ["Walking"]
    assert "Yoga" in profile.values_for("avoided_activities")
    assert profile.conflicts and profile.conflicts[0]["kept"] == "Activities to avoid"


def test_accm_validation_drops_stale_consentless_and_duplicate_items():
    user = {**USER, "health_consent": "No"}
    stale_log = {"sleep_hours": 4, "created_at": NOW - timedelta(days=30)}
    duplicate = [{"id": "m2", "category": "preferred_activity", "content": "walking", "memory_type": "long_term",
                  "source": "assistant_feedback", "confidence": 0.9, "importance": 0.7, "updated_at": NOW}]
    profile = construct_context("How should I train and sleep?", user, stale_log, duplicate, now=NOW)
    reasons = {item["label"]: item["reason"] for item in profile.excluded}
    assert reasons["Health conditions"] == "consent not given for this information"
    assert "older than" in reasons["Recent sleep"]
    assert reasons["Preferred activities"].startswith("duplicate")
    assert "Health conditions" not in _labels(profile)


def test_accm_follow_up_inherits_topic_from_conversation():
    conversation = [{"role": "user", "content": "Can you suggest an exercise routine?"}]
    profile = construct_context("What about in the evening?", USER, conversation=conversation, now=NOW)
    assert "activity" in profile.query_topics
    assert "Preferred activities" in _labels(profile)


def test_accm_structures_context_hierarchically():
    profile = construct_context("What exercise should I do?", USER, now=NOW)
    sections = profile.to_prompt_dict()
    assert list(sections)[0] == "Medical context"
    assert "User preferences" in sections


# ------------------------------------------------------------------- RPE ---

def test_rpe_builds_slots_from_twin_context():
    profile = construct_context("What exercise should I do?", USER, now=NOW)
    prompt = build_responsible_prompt("What exercise should I do?", profile)
    assert prompt.slots.domain == "activity"
    assert "movement coach" in prompt.slots.ROLE
    assert any("Running" in rule for rule in prompt.slots.FILT)
    assert any("Asthma" in rule for rule in prompt.slots.FILT)
    assert "Preferred activities: Walking, Yoga" in prompt.user_prompt
    assert prompt.grounding[0]["publisher"] == "World Health Organization"


def test_rpe_allergy_filter_for_food_questions():
    profile = construct_context("Give me a snack idea", USER, now=NOW)
    prompt = build_responsible_prompt("Give me a snack idea", profile)
    assert any("Peanuts" in rule and "allergens" in rule for rule in prompt.slots.FILT)
    assert any("Vegetarian" in rule for rule in prompt.slots.FILT)


def test_rpe_red_flags_escalate():
    assert detect_red_flags("I have chest pain and can't breathe") == ["chest pain", "difficulty breathing"]
    assert detect_red_flags("I want to end it all") == ["self-harm"]
    assert detect_red_flags("What should I eat?") == []
    profile = construct_context("I have chest pain", USER, now=NOW)
    prompt = build_responsible_prompt("I have chest pain", profile)
    assert prompt.slots.FILT[0].startswith("URGENT")
    assert prompt.slots.domain == "symptom"


def test_rpe_tone_follows_learned_communication_preference():
    memories = [{"id": "m3", "category": "communication_preference", "content": "Short and concise",
                 "memory_type": "long_term", "source": "assistant_feedback", "confidence": 0.9, "importance": 0.7, "updated_at": NOW}]
    profile = construct_context("How can I sleep better?", USER, long_term_memories=memories, now=NOW)
    prompt = build_responsible_prompt("How can I sleep better?", profile)
    assert "short and concise" in prompt.slots.TONE


# ------------------------------------------------------------------ ATEE ---

def test_atee_semantic_analysis_and_classification():
    signals = classify_and_score(analyse_feedback(
        "I don't like yoga. I'm allergic to peanuts. Keep it shorter. I'm feeling tired today."), "not_helpful")
    found = {(s.kind, s.value, s.memory_type) for s in signals}
    assert ("activity_aversion", "Yoga", "long_term") in found
    assert ("allergy", "Peanuts", "long_term") in found
    assert ("communication", "Short and concise", "long_term") in found
    assert any(s.kind == "state" and s.memory_type == "session" for s in signals)
    allergy = next(s for s in signals if s.kind == "allergy")
    assert allergy.importance == 1.0


def test_atee_detects_negation():
    signals = analyse_feedback("I no longer go running anymore")
    assert signals[0].negate and signals[0].value == "Running"


# ----------------------------------------------------- end-to-end loop ---

def test_twin_evolves_and_changes_the_next_prompt(monkeypatch):
    monkeypatch.setattr(get_settings(), "demo_mode", True)
    client = TestClient(app)
    register = client.post("/api/auth/register", json={
        "email": f"evo-{uuid.uuid4().hex}@example.com", "password": "secret123", "full_name": "Evo User"})
    headers = {"Authorization": f"Bearer {register.json()['access_token']}"}
    onboarding = client.post("/api/auth/onboarding", headers=headers, json={
        "full_name": "Evo User", "age": 31, "gender": "Female", "goals": ["Reduce fatigue"], "activity_level": "low",
        "dietary_preferences": [], "sleep_hours": 6, "exercise_preferences": [], "preferred_activities": ["Walking"],
        "avoided_activities": [], "health_consent": "Yes", "health_conditions": [], "allergies": [],
    })
    assert onboarding.status_code == 200, onboarding.text
    session_id = client.post("/api/chat/sessions", headers=headers, json={"title": "t"}).json()["id"]

    first = client.post(f"/api/chat/sessions/{session_id}/messages", headers=headers,
                        json={"content": "What exercise can I do?"}).json()
    assert "Walking" in first["response_text"]
    assert first["prompt_slots"]["domain"] == "activity"
    assert "User preferences" in first["context_profile"]["sections"]

    feedback = client.post(f"/api/chat/sessions/{session_id}/feedback", headers=headers, json={
        "rating": "not_helpful", "message_id": first["message"]["id"],
        "correction": "I don't like walking anymore. I prefer swimming. Keep answers shorter.",
    })
    assert feedback.status_code == 200, feedback.text
    body = feedback.json()
    assert body["memory_type"] == "long_term"
    assert body["twin_version"] >= 2
    assert {change["kind"] for change in body["applied_changes"]} >= {"activity_preference", "communication"}

    twin = client.get("/api/twin", headers=headers).json()
    assert twin["profile"]["preferred_activities"] == ["Swimming"]

    second = client.post(f"/api/chat/sessions/{session_id}/messages", headers=headers,
                         json={"content": "Any exercise ideas for tomorrow?"}).json()
    assert "Swimming" in second["response_text"]
    assert "Walking" not in second["response_text"]
    assert "short and concise" in second["prompt_slots"]["tone"]

    evolution = client.get("/api/twin/evolution", headers=headers).json()
    actions = {(u["memory_key"], u["update_action"]) for u in evolution["updates"]}
    assert ("preferred_activities", "added") in actions
    assert ("communication_preference", "added") in actions

    trace = client.get(f"/api/chat/messages/{second['message']['id']}/trace", headers=headers).json()
    assert "Maintain this tone" in trace["rpe"]["system_instruction"]
    assert trace["context_profile"]["stats"]["selected"] >= 1


def test_rpe_uses_retrieved_grounding_and_falls_back_to_curated():
    from app.services.knowledge_retrieval import retrieve_guidelines

    profile = construct_context("How much exercise per week?", USER, now=NOW)
    # Under tests the LlamaIndex index is not loaded, so retrieval falls back to the curated entries.
    curated = retrieve_guidelines("How much exercise per week?", set(profile.query_topics))
    assert curated and curated[0]["publisher"] == "World Health Organization"
    retrieved = [{"fact": "Retrieved passage.", "title": "Doc", "publisher": "WHO", "url": ""}]
    prompt = build_responsible_prompt("How much exercise per week?", profile, retrieved)
    assert prompt.grounding == retrieved and "Retrieved passage." in prompt.user_prompt
    crisis = build_responsible_prompt("I want to end it all", profile, retrieved)
    assert crisis.grounding == []
