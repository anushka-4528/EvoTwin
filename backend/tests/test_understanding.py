"""The twin learns facts that fit no predefined template (model replies are simulated here)."""

import json
import uuid

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import app
from app.services.accm import construct_context
from app.services.ai_gemini import GeminiAPIError, parse_gemini_payload
from app.services.rpe import build_responsible_prompt
from app.services.understanding import parse_updates
from app.services.vector_service import SENSITIVE_CATEGORIES

client = TestClient(app)
FASTING_MESSAGE = "im muslim so i dont eat as i fast during these days"
FASTING = {"fact": "Fasts during the day for religious reasons, so eats only after sunset", "quote": "i dont eat as i fast during these days",
           "type": "fact", "action": "add", "replaces": None, "limits": True, "lasts": 30, "sensitive": "personal",
           "topics": ["nutrition", "hydration", "activity"], "relevant_when": "meals, drinks, workouts, energy"}
CAR = {"fact": "Shares one car, so can only reach the pool on weekdays", "quote": "we share one car", "type": "fact", "limits": True,
       "lasts": "lasting", "sensitive": "none", "topics": ["activity"], "relevant_when": "planning exercise"}


@pytest.fixture
def chat(monkeypatch):
    """A real user and app; only the model's reply is simulated."""
    monkeypatch.setattr(get_settings(), "demo_mode", False)
    replies, prompts = {"updates": []}, []

    async def answer(prompt, history=None):
        prompts.append(prompt)
        return {"response_text": "ok", "personalized_observations": [], "recommendations": [], "rationale": "", "uncertainty": "",
                "evidence_sources": [], "safety_notice": "", "follow_up_question": None, "twin_updates": replies["updates"],
                "context_selection": replies.get("selection")}

    async def extract(text, saved):
        if isinstance(replies["updates"], Exception):
            raise replies["updates"]
        return replies["updates"]

    monkeypatch.setattr("app.api.chat.generate_gemini_response", answer)
    monkeypatch.setattr("app.api.chat.extract_twin_updates", extract)

    class Chat:
        def __init__(self, **profile):
            token = client.post("/api/auth/register", json={"email": f"u-{uuid.uuid4().hex[:8]}@example.com", "password": "password123",
                                                             "full_name": "T"}).json()["access_token"]
            self.headers = {"Authorization": f"Bearer {token}"}
            body = {"full_name": "T", "age": 30, "gender": "Male", "goals": ["Stay fit"], "activity_level": "moderate", "sleep_hours": 7,
                    "dietary_preferences": [], "exercise_preferences": [], "preferred_activities": [], "avoided_activities": [],
                    "health_consent": "Yes", "health_conditions": [], "allergies": [], **profile}
            assert client.post("/api/auth/onboarding", headers=self.headers, json=body).status_code == 200
            self.session = client.post("/api/chat/sessions", headers=self.headers, json={"title": "t"}).json()["id"]

        def say(self, text, *updates):
            replies["updates"] = list(updates)
            response = client.post(f"/api/chat/sessions/{self.session}/messages", headers=self.headers, json={"content": text})
            assert response.status_code == 200, response.text
            return response.json()

        def feedback(self, text, updates):
            replies["updates"] = updates
            return client.post(f"/api/chat/sessions/{self.session}/feedback", headers=self.headers,
                               json={"rating": "not_helpful", "correction": text}).json()

        def confirm(self, change, action="confirm"):
            assert client.post(f"/api/twin/evolution/{change['id']}/{action}", headers=self.headers).status_code == 200

        def twin(self):
            return client.get("/api/twin", headers=self.headers).json()

        def saved(self):
            return [m["content"] for m in self.twin()["long_term_memories"] if m["source"] != "onboarding"]

    Chat.prompts, Chat.replies = prompts, replies
    return Chat


def test_fasting_example_from_message_to_later_answer(chat):
    user = chat()
    evolution = user.say(FASTING_MESSAGE, FASTING)["memory_evolution"]
    assert user.saved() == []  # religion is private: nothing is saved before the user agrees
    user.confirm(evolution["pending_change"])
    assert user.saved() == [FASTING["fact"]]

    for question in ("What should I have for lunch?", "Plan a workout for me", "How much water should I drink?", "Suggest a good routine"):
        body = user.say(question)
        assert FASTING["fact"] in [c["value"] for c in body["context_used"]], question
        assert FASTING["quote"] in chat.prompts[-1].user_prompt  # the user's own words are kept
        assert "must be possible and acceptable" in chat.prompts[-1].system_instruction
    stored = [m for m in user.twin()["long_term_memories"] if m["category"] == "private_fact"]
    assert len(stored) == 1 and stored[0]["expires_at"]  # temporary: it ends by itself


def test_declined_private_fact_is_not_saved(chat):
    user = chat()
    user.confirm(user.say(FASTING_MESSAGE, FASTING)["memory_evolution"]["pending_change"], "reject")
    assert user.saved() == []


def test_everyday_fact_is_saved_directly_and_used_when_it_matters(chat):
    user = chat()
    evolution = user.say("we share one car so the pool only works on weekdays", CAR)["memory_evolution"]
    assert evolution["pending_change"] is None and user.saved() == [CAR["fact"]]
    assert CAR["fact"] in [c["value"] for c in user.say("Which exercise should I do?")["context_used"]]
    likes = {"fact": "Listens to podcasts while walking", "quote": "i listen to podcasts on walks", "type": "fact", "limits": False,
             "sensitive": "none", "topics": ["activity"]}
    user.say("i listen to podcasts on walks", likes)
    assert likes["fact"] in [c["value"] for c in user.say("Which exercise should I do?")["context_used"]]
    chat.replies["selection"] = []  # the model judges that nothing matters here
    answer = user.say("What can I cook for dinner?")
    assert answer["context_used"] == [] and likes["fact"] in [e["value"] for e in answer["context_profile"]["excluded"]]


def test_a_limit_is_considered_for_any_question(chat):
    user = chat()
    budget = {"fact": "Has very little money to spend this year", "quote": "i am broke this year", "type": "fact", "limits": True, "lasts": 300,
              "sensitive": "none", "topics": ["stress"]}
    user.say("i am broke this year", budget)
    assert budget["fact"] in [c["value"] for c in user.say("What can I cook for dinner?")["context_used"]]
    assert budget["fact"] in chat.prompts[-1].system_instruction


def test_a_described_situation_is_not_squeezed_into_a_category():
    signal = parse_updates([{**FASTING, "type": "diet", "lasts": "lasting"}], FASTING_MESSAGE)[0]
    assert (signal.kind, signal.category, signal.limits, signal.expires_days) == ("fact", "private_fact", True, 30)
    assert parse_updates([{**CAR, "type": "diet", "fact": "Vegan", "quote": "I'm vegan"}], "I'm vegan")[0].kind == "diet"
    assert parse_updates([{"fact": "Wants dinner ideas", "quote": "dinner ideas", "type": "goal", "lasts": "today"}], "any dinner ideas?") == []


def test_temporary_wording_never_becomes_permanent():
    signal = parse_updates([{**FASTING, "lasts": "lasting"}], FASTING_MESSAGE)[0]
    assert signal.expires_days == 30


def test_new_situation_replaces_the_old_one(chat):
    user = chat()
    user.say("we share one car so the pool only works on weekdays", CAR)
    user.say("I bought my own car, I can swim whenever", {**CAR, "fact": "Has own car and can swim any day", "quote": "I bought my own car",
                                                          "replaces": f"About you: {CAR['fact']}", "limits": False})
    assert user.saved() == ["Has own car and can swim any day"]


def test_known_types_still_update_the_profile(chat):
    user = chat(preferred_activities=["Badminton"])
    user.say("Done with badminton, rock climbing is my thing now",
             {"fact": "Badminton", "quote": "Done with badminton", "type": "activity_liked", "action": "remove"},
             {"fact": "Rock climbing", "quote": "rock climbing is my thing now", "type": "activity_liked", "action": "add"})
    assert user.twin()["profile"]["preferred_activities"] == ["Rock climbing"]


def test_removing_an_allergy_needs_confirmation(chat):
    user = chat(allergies=["Peanuts"])
    change = user.say("tests say peanuts are fine for me", {"fact": "Peanuts", "quote": "peanuts are fine for me", "type": "allergy",
                                                             "action": "remove"})["memory_evolution"]["pending_change"]
    assert user.twin()["profile"]["allergies"] == ["Peanuts"]
    user.confirm(change)
    assert user.twin()["profile"]["allergies"] == []


def test_every_private_fact_in_one_message_can_be_confirmed(chat):
    user = chat()
    health = {**FASTING, "fact": "Gets dizzy when standing up fast", "quote": "get dizzy when i stand up fast", "sensitive": "none", "lasts": "lasting"}
    evolution = user.say(FASTING_MESSAGE + " and i get dizzy when i stand up fast", FASTING, health)["memory_evolution"]
    assert [c["category"] for c in evolution["pending_changes"]] == ["private_fact", "health_fact"]  # health detected even if unflagged
    for change in evolution["pending_changes"]:
        user.confirm(change)
    assert len(user.saved()) == 2


def test_health_facts_are_not_saved_without_consent(chat):
    user = chat(health_consent="No")
    evolution = user.say("i get dizzy when i stand up fast", {**FASTING, "fact": "Gets dizzy when standing up", "sensitive": "health",
                                                              "quote": "i get dizzy when i stand up fast"})["memory_evolution"]
    assert user.saved() == [] and evolution["pending_change"] is None and "Not saved" in evolution["summary"]


def test_nothing_is_learned_from_a_self_harm_message(chat):
    user = chat()
    text = "I want to end my life"
    assert user.say(text, {**CAR, "fact": "Wants to end life", "quote": text})["memory_evolution"] is None
    assert user.saved() == []


def test_written_feedback_is_understood_and_falls_back_to_rules(chat):
    user = chat()
    user.say("Which exercise should I do?")
    wish = {"fact": "Use examples with Indian food", "quote": "give examples with indian food", "type": "answer_style"}
    user.feedback("give examples with indian food", [wish])
    assert "use examples with indian food" in user.say("What should I eat?")["prompt_slots"]["tone"]
    user.feedback("too long", GeminiAPIError("down"))
    assert "Short and concise" in user.saved()


def test_unverifiable_or_malformed_updates_are_ignored():
    message = "I work at a school. What should I eat?"
    good = {"fact": "Works at a school", "quote": "I work at a school", "topics": ["stress", "nonsense"], "sensitive": "odd", "lasts": "soon"}
    signals = parse_updates([{**good, "quote": "I am a pilot in the army"}, "text", {}, {"fact": ["x"], "quote": message}, good], message)
    assert [(s.value, s.category, s.memory_type) for s in signals] == [("Works at a school", "personal_fact", "long_term")]
    assert parse_updates(None, message) is None and parse_updates("none", message) is None and parse_updates([], message) == []


def test_missed_allergy_is_still_caught():
    assert [(s.kind, s.value) for s in parse_updates([], "I'm allergic to sesame. Lunch ideas?")] == [("allergy", "Sesame")]
    assert parse_updates([], "I'm not allergic to sesame.") == []
    assert parse_updates([], "Am I allergic to sesame?") == []


def test_bad_updates_never_break_the_answer():
    text = json.dumps({"response_text": "hi", "personalized_observations": [], "recommendations": [], "rationale": "r", "uncertainty": "u",
                       "twin_updates": {"oops": 1}})
    prompt = build_responsible_prompt("hello", construct_context("hello", {}))
    result = parse_gemini_payload({"candidates": [{"content": {"parts": [{"text": text}]}}]}, prompt)
    assert result["response_text"] == "hi" and parse_updates(result["twin_updates"], "hello") is None


def test_a_malformed_reply_is_asked_again_once(monkeypatch):
    import asyncio

    from app.services import ai_gemini

    good = json.dumps({"response_text": "hi", "personalized_observations": [], "recommendations": [], "rationale": "r", "uncertainty": "u"})
    texts = ["{}", good]

    async def post(_body):
        return {"candidates": [{"content": {"parts": [{"text": texts.pop(0)}]}}]}

    monkeypatch.setattr(ai_gemini, "_post", post)
    prompt = build_responsible_prompt("hello", construct_context("hello", {}))
    assert asyncio.run(ai_gemini.generate_gemini_response(prompt))["response_text"] == "hi"
    texts[:] = ["{}", "{}", good]
    with pytest.raises(GeminiAPIError):
        asyncio.run(ai_gemini.generate_gemini_response(prompt))


def test_a_permanent_condition_is_a_lasting_fact_not_a_problem_to_follow():
    text = "I lost my hearing years ago"
    update = {"fact": "Is deaf", "quote": text, "type": "state", "concern": "hearing loss", "status": "new", "lasts": "lasting",
              "sensitive": "health", "limits": True}
    signal = parse_updates([update], text)[0]
    assert (signal.concern, signal.category, signal.limits, signal.expires_days) == (None, "health_fact", True, None)
    assert parse_updates([{**update, "status": "still"}], text)[0].concern is None
    assert parse_updates([{**update, "status": "still"}], text, ["Hearing loss"])[0].concern == "hearing loss"  # already followed
    assert parse_updates([{**update, "lasts": "today"}], text)[0].concern == "hearing loss"


def test_private_facts_stay_out_of_the_vector_index():
    assert {"private_fact", "health_fact"} <= SENSITIVE_CATEGORIES
