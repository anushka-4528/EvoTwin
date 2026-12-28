"""The ACCM must judge relevance by meaning: no topic word list may decide what the model gets to see."""

import pytest

from app.services.accm import SHORTLIST, construct_context
from app.services.rpe import EXAMPLES, build_responsible_prompt, closest_examples

USER = {
    "goals": ["Feel better"], "preferred_activities": ["Badminton"], "avoided_activities": ["Skipping rope"],
    "dietary_preferences": ["Vegan"], "allergies": ["Sesame"], "health_consent": "Yes", "sleep_hours": 7,
}
PATTERN = {"id": "p1", "category": "health_pattern", "content": "Often reports feeling stressed", "source": "assistant_feedback",
           "confidence": 0.9, "importance": 0.85}


def note(number, content, category="preference", **extra):
    return {"id": f"n{number}", "category": category, "content": content, "confidence": 0.8, "importance": 0.6, **extra}


def keys(profile):
    return {item["key"] for item in profile.context_used()}


@pytest.mark.parametrize("query", ["Help me set up better habits for January", "How can I unwind after work?", "What can I cook tonight?",
                                   "And at the weekend?", "zxqv blorp"])
def test_every_valid_detail_reaches_the_model_whatever_the_wording(query):
    profile = construct_context(query, USER, long_term_memories=[note(1, "Plays the harmonica")],
                                conversation=[{"role": "user", "content": "What could I cook on Sunday?"}])
    assert {"goal", "preferred_activities", "avoided_activities", "dietary_preferences", "allergy", "preference"} <= keys(profile)
    assert "conversation" not in keys(profile)  # earlier turns are chat history, not saved context


def test_the_model_selects_by_number_and_gives_reasons():
    profile = construct_context("How can I unwind after work?", USER, long_term_memories=[note(1, "Plays the harmonica")])
    prompt = build_responsible_prompt("How can I unwind after work?", profile)
    number = next(n for n, item in profile.numbered().items() if item.value == "Plays the harmonica")
    assert f"[{number}] Preference: Plays the harmonica" in prompt.user_prompt
    assert "not by shared words" in prompt.system_instruction and "context_selection" in prompt.system_instruction
    profile.apply_selection([{"item": number, "why": "a calm hobby"}, {"item": 999, "why": "does not exist"}])
    used = profile.context_used()
    assert [(item["value"], item["reason"]) for item in used] == [("Plays the harmonica", "a calm hobby")]
    reasons = {item["label"]: item["reason"] for item in profile.excluded}
    assert "safety rule" in reasons["Allergies"] and "does not matter" in reasons["Preferred activities"]
    assert profile.stats["selected"] == 1 and profile.scorer == "model"


@pytest.mark.parametrize("selection,kept", [([], 0), (None, 6), ("all", 6), ([{"item": "x"}], 6), ([{"item": 777}], 6), (["[2]", 2], 1), ([{"why": "?"}, 1], 1)])
def test_selection_is_validated(selection, kept):
    profile = construct_context("hello", USER)
    assert len(profile.selected) == 6
    profile.apply_selection(selection)
    assert len(profile.selected) == kept


def test_how_the_user_likes_answers_is_never_up_for_selection():
    style = note(1, "Short and concise", "communication_preference")
    profile = construct_context("hello", USER, long_term_memories=[style])
    assert style["content"] not in [item.value for item in profile.numbered().values()]
    profile.apply_selection([])
    assert keys(profile) == {"communication_preference"}


def test_a_very_large_twin_is_shortlisted_by_meaning_without_losing_limits():
    memories = [note(i, f"Collects item {i}") for i in range(100)]
    memories += [note(200, "Cannot leave the house in the evening", "personal_fact", understood=True, limits=True), note(201, "Plays the harmonica")]
    hits = [{"memory_id": "n201", "semantic_similarity": 0.5}, {"memory_id": "n3", "semantic_similarity": 0.05}]
    profile = construct_context("How can I unwind?", USER, long_term_memories=memories, semantic_hits=hits)
    values = [item.value for item in profile.selected]
    assert len(values) == SHORTLIST and {"Cannot leave the house in the evening", "Plays the harmonica", "Sesame", "Vegan"} <= set(values)
    assert any("outside the top" in item["reason"] for item in profile.excluded)


def test_safety_rules_hold_for_every_question():
    for query in ("What should I pack for a day trip?", "How can I unwind?"):
        text = build_responsible_prompt(query, construct_context(query, USER)).system_instruction
        assert "Sesame" in text and "Vegan" in text and "Skipping rope" in text


def test_role_and_tone_do_not_depend_on_word_lists():
    slots = [build_responsible_prompt(query, construct_context(query, {})).slots for query in
             ("Which workout suits me?", "How can I unwind?", "What can I cook?")]
    assert len({slot.ROLE for slot in slots}) == len({slot.TONE for slot in slots}) == 1


def test_examples_are_chosen_by_similarity():
    def similarities(_query, texts):
        return [1.0 if "vegetarian" in text else 0.0 for text in texts]

    assert "vegetarian" in closest_examples("anything", similarities)[0]["query"]
    assert closest_examples("anything", lambda *_: []) is None and len(EXAMPLES) > 5


def test_withdrawn_consent_still_blocks_health_details():
    assert "allergy" not in keys(construct_context("Ideas for Sunday with my kids?", {**USER, "health_consent": "No"}))


def test_saved_pattern_becomes_a_prompt_rule():
    query = "Which workout suits me?"
    profile = construct_context(query, USER, long_term_memories=[PATTERN])
    text = build_responsible_prompt(query, profile).system_instruction
    assert "Often reports feeling stressed" in text and "healthcare professional if it keeps happening" in text
    assert "on several different days" not in build_responsible_prompt(query, construct_context(query, USER)).system_instruction
