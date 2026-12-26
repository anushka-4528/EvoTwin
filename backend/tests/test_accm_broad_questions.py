"""ACCM must not drop the user's context just because a question names no topic."""

import pytest

from app.services.accm import construct_context
from app.services.rpe import build_responsible_prompt

USER = {
    "goals": ["Feel better"], "preferred_activities": ["Badminton"], "avoided_activities": ["Skipping rope"],
    "dietary_preferences": ["Vegan"], "allergies": ["Sesame"], "health_consent": "Yes", "sleep_hours": 7,
}
PATTERN = {"id": "p1", "category": "health_pattern", "content": "Often reports feeling stressed", "source": "assistant_feedback",
           "confidence": 0.9, "importance": 0.85}


def keys(query, **kwargs):
    return {item["key"] for item in construct_context(query, USER, **kwargs).context_used()}


@pytest.mark.parametrize("query", ["Help me set up better habits for January", "What should I pack for a day trip?",
                                   "Ideas for Sunday with my kids?"])
def test_broad_question_keeps_preferences_and_safety_items(query):
    assert {"goal", "preferred_activities", "avoided_activities", "dietary_preferences", "allergy"} <= keys(query)


def test_broad_question_passes_safety_rules_to_the_prompt():
    prompt = build_responsible_prompt("What should I pack for a day trip?", construct_context("What should I pack for a day trip?", USER))
    assert "Sesame" in prompt.system_instruction and "Vegan" in prompt.system_instruction and "Skipping rope" in prompt.system_instruction
    assert prompt.slots.domain == "general"


def test_active_is_an_activity_question():
    found = keys("I want to be more active at the office")
    assert {"preferred_activities", "avoided_activities"} <= found
    assert not {"allergy", "dietary_preferences"} & found


def test_weight_question_includes_allergies():
    assert "allergy" in keys("How do I reach a healthy weight?")


@pytest.mark.parametrize("query", ["Thanks a lot!", "hello", "good morning", "ok"])
def test_small_talk_pulls_no_health_details(query):
    assert not {"allergy", "avoided_activities", "dietary_preferences"} & keys(query)


def test_specific_question_is_still_selective():
    assert not {"preferred_activities", "avoided_activities", "sleep"} & keys("What can I cook tonight?")


def test_follow_up_keeps_the_previous_topic():
    found = keys("And at the weekend?", conversation=[{"role": "user", "content": "Which workout suits me?"}])
    assert "preferred_activities" in found and "allergy" not in found


def test_withdrawn_consent_still_blocks_health_details():
    profile = construct_context("Ideas for Sunday with my kids?", {**USER, "health_consent": "No"})
    assert "allergy" not in {item["key"] for item in profile.context_used()}


def test_saved_pattern_becomes_a_prompt_rule():
    query = "Which workout suits me?"
    profile = construct_context(query, USER, long_term_memories=[PATTERN])
    text = build_responsible_prompt(query, profile).system_instruction
    assert "Often reports feeling stressed" in text and "healthcare professional if it keeps happening" in text
    assert "on several different days" not in build_responsible_prompt(query, construct_context(query, USER)).system_instruction
