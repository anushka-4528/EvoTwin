"""A problem is followed from day to day in any wording (model replies are simulated here)."""

import asyncio

import pytest

from app.core import clock
from app.core.crypto import is_encrypted
from app.database.connection import get_raw_db
from tests.test_understanding import chat, client  # noqa: F401 - shared fixture

NECK = "right-side neck pain"
ASK = "kind check on how it is now"


@pytest.fixture(autouse=True)
def reset_clock():
    clock.reset()
    yield
    clock.reset()


def news(quote, status, concern=NECK):
    return {"fact": f"Feels: {quote}", "quote": quote, "type": "state", "lasts": "today", "sensitive": "health", "topics": ["symptom"],
            "concern": concern, "status": status}


def say(user, day, text, status, concern=NECK):
    clock.set_offset_days(day)
    return user.say(text, news(text, status, concern))["memory_evolution"]


def raw(user, collection):
    user_id = client.get("/api/auth/me", headers=user.headers).json()["id"]

    async def load():
        return [doc async for doc in get_raw_db()[collection].find({"user_id": user_id})]

    return asyncio.run(load())


def pending(user):
    return client.get("/api/twin/evolution/pending", headers=user.headers).json()


def patterns(user):
    return [m["content"] for m in user.twin()["long_term_memories"] if m["category"] == "health_pattern"]


def test_same_problem_in_three_wordings_is_followed_and_proposed(chat):  # noqa: F811
    user = chat()
    assert not say(user, 0, "my right side of neck is paining", "new")["pending_changes"]
    second = say(user, 1, "i still feel pain in my neck on the right side", "still")
    assert not second["pending_changes"] and "2 days" in second["summary"]
    third = say(user, 2, "my neck pain is not going away", "still")
    assert [c["value"] for c in third["pending_changes"]] == [f"Recurring {NECK}"] and patterns(user) == []
    user.confirm(third["pending_change"])
    assert patterns(user) == [f"Recurring {NECK}"]
    assert len(raw(user, "concerns")) == 1


def test_earlier_suggestion_is_passed_on_so_it_is_not_repeated(chat, monkeypatch):  # noqa: F811
    user = chat()

    async def answer(prompt, history=None):
        chat.prompts.append(prompt)
        return {"response_text": "ok", "personalized_observations": [], "recommendations": ["Apply a warm towel"], "rationale": "", "uncertainty": "",
                "evidence_sources": [], "safety_notice": "", "follow_up_question": None, "twin_updates": [news("my neck hurts", "new")]}

    monkeypatch.setattr("app.api.chat.generate_gemini_response", answer)
    user.say("my neck hurts")
    clock.set_offset_days(1)
    user.say("my neck hurts")
    text = chat.prompts[-1].user_prompt
    assert "already suggested: Apply a warm towel" in text and "something different" in text


def test_asked_once_on_a_later_day_one_problem_at_a_time(chat):  # noqa: F811
    user = chat()
    say(user, 0, "my neck hurts", "new")
    say(user, 0, "my stomach burns", "new", "burning stomach")
    user.say("What should I eat?")
    assert ASK not in chat.prompts[-1].user_prompt  # not on the same day
    clock.set_offset_days(1)
    asked = []
    for _ in range(3):
        user.say("What should I eat?")
        text = chat.prompts[-1].user_prompt
        asked.append(next((name for name in (NECK, "burning stomach") if f"since: {name}" in text), None))
    assert set(asked[:2]) == {NECK, "burning stomach"} and asked[2] is None


def test_better_is_not_counted_and_gone_closes_it(chat):  # noqa: F811
    user = chat()
    say(user, 0, "my neck hurts", "new")
    say(user, 1, "neck still hurts", "still")
    assert not say(user, 2, "a bit better", "better")["pending_changes"]
    say(user, 3, "it is completely fine now", "gone")
    user.say("What should I eat?")
    assert NECK not in chat.prompts[-1].user_prompt and raw(user, "state_observations") == []
    assert not [m for m in user.twin()["session_memories"] if m["category"] == "current_state"]
    # It comes back later: counting starts again.
    assert not say(user, 4, "my neck hurts", "new")["pending_changes"]


def test_gone_withdraws_an_open_proposal_and_asks_before_removing_a_saved_pattern(chat):  # noqa: F811
    user = chat()
    for day in range(3):
        last = say(user, day, "my neck hurts", "still")
    say(user, 3, "neck is fine", "gone")
    assert pending(user) == []

    for day in range(4, 7):
        last = say(user, day, "my neck hurts", "still")
    user.confirm(last["pending_change"])
    change = say(user, 8, "neck is fine", "gone")["pending_change"]
    assert patterns(user) == [f"Recurring {NECK}"]  # protected until the user agrees
    user.confirm(change)
    assert patterns(user) == []


def test_declined_pattern_is_not_asked_again_straight_away(chat):  # noqa: F811
    user = chat()
    for day in range(3):
        last = say(user, day, "my neck hurts", "still")
    user.confirm(last["pending_change"], "reject")
    assert not say(user, 3, "my neck hurts", "still")["pending_changes"]
    assert not say(user, 4, "my neck hurts", "still")["pending_changes"]
    assert say(user, 5, "my neck hurts", "still")["pending_changes"]


def test_an_unmentioned_problem_is_forgotten_after_two_weeks(chat):  # noqa: F811
    user = chat()
    say(user, 0, "my neck hurts", "new")
    clock.set_offset_days(14)
    user.say("What should I eat?")
    assert NECK not in chat.prompts[-1].user_prompt and raw(user, "concerns") == []


def test_problems_are_encrypted_and_need_health_consent(chat, monkeypatch):  # noqa: F811
    monkeypatch.setattr("app.services.memory_service.vector_memory_service.delete_memory", lambda _: True)
    user = chat()
    say(user, 0, "my neck hurts", "new")
    stored = raw(user, "concerns")[0]
    assert is_encrypted(stored["name"]) and is_encrypted(stored["trend"]) and "neck" not in str(stored)
    assert client.put("/api/auth/me", headers=user.headers, json={"health_consent": "No"}).status_code == 200
    assert raw(user, "concerns") == [] and raw(user, "state_observations") == []
    say(user, 1, "my neck hurts", "new")
    assert raw(user, "concerns") == []


def test_dislike_in_three_wordings_is_one_lasting_preference(chat):  # noqa: F811
    user = chat()
    for day, text in enumerate(("i hate running", "i dont like to run", "running is exhausting i dont like it")):
        clock.set_offset_days(day)
        user.say(text, {"fact": "Running", "quote": text, "type": "activity_to_avoid", "lasts": "lasting", "topics": ["activity"]})
    saved = [m for m in user.twin()["long_term_memories"] if m["content"] == "Running"]
    assert len(saved) == 1 and not saved[0]["expires_at"] and user.twin()["profile"]["avoided_activities"] == ["Running"]


def test_feedback_text_can_update_a_followed_problem(chat, monkeypatch):  # noqa: F811
    user = chat()
    say(user, 0, "my neck hurts", "new")
    seen = []

    async def extract(text, saved):
        seen.extend(saved)
        return [news(text, "gone")]

    monkeypatch.setattr("app.api.chat.extract_twin_updates", extract)
    user.feedback("neck is fine now", [])
    assert f"Problem mentioned recently: {NECK}" in seen
    user.say("What should I eat?")
    assert NECK not in chat.prompts[-1].user_prompt
