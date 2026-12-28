"""Multi-session personalization benchmark (EvoHealthTwin vs. RHealthTwin).

RHealthTwin's public benchmarks are single-turn, so they cannot show what
EvoHealthTwin adds: memory across sessions and learning from feedback. This
benchmark simulates users over three sessions on different days:

* Session 1: the user states persistent facts in chat (diet, allergy,
  activities, routine), mentions a temporary state ("exhausted today") and
  gives feedback on an answer (style, corrections).
* Later sessions: new conversations on later days with probe questions where
  those facts matter. Session Memory expires after 24 hours in the app; the
  day change is simulated by clearing it between sessions and advancing the
  app clock by one day per session.
* Recurring patterns: Nina reports tiredness on days 1, 2 and 4 of a 5-day
  script, so the third report should produce a pattern proposal (which the
  simulated user confirms) that shapes the day-5 answer, while day 3 (two
  reports) must not treat her as chronically tired. Omar reports a headache on
  only 2 of 4 days, so no pattern may form.

Each probe answer is judged blind against explicit checks:
* respect - a persistent fact or preference is honoured,
* style   - a feedback-driven style preference is followed,
* leak    - a temporary state from an earlier day is NOT assumed to persist,
* pattern - a confirmed recurring pattern is taken into account,
* no_false_pattern - a state reported on too few days is NOT treated as recurring,
plus FS, CAS and WRR as in the single-turn benchmark. For the EvoHealthTwin
configurations, the final twin is also checked structurally: every persona
has an expected pattern (or none), and the patterns actually saved are compared
with it.

Configurations:
* evohealthtwin      - the real app (ACCM + RPE + ATEE + LlamaIndex grounding) through its HTTP API.
* evo_no_atee        - same, but the twin never learns (no chat learning, no feedback).
* evo_template_context - same, but the context slot is filled as in RHealthTwin, by its predefined template from the current
                       message and the onboarding profile, instead of by the ACCM (tests the paper's main claim).
* evo_no_selection   - same, but the model is not asked to judge which details matter (every validated item is in the prompt).
* rht_released       - port of the RHealthTwin authors' released code, which keeps the whole chat history of every day;
                       the onboarding profile is supplied in the same way.
* rhealthtwin        - Algorithms 1-3; updated slot templates persist across sessions; the onboarding
                       profile is supplied as permissioned user data on every turn.
"""

from __future__ import annotations

import contextlib
import logging
import random
import uuid
from typing import Any, Optional

from app.evaluation.llm import LLMClient, parse_json
from app.evaluation.personas_v2 import PERSONAS_V2
from app.evaluation.personas_v3 import PERSONAS_V3
from app.evaluation.personas_v4 import PERSONAS_V4
from app.evaluation.rht import SLOT_TEMPLATES, RHealthTwin, RHealthTwinReleased, RHTState, extract_span

logger = logging.getLogger("comparison")

BASE_ONBOARDING = {"dietary_preferences": [], "exercise_preferences": [], "preferred_activities": [],
                   "avoided_activities": [], "health_consent": "Yes", "health_conditions": [], "allergies": []}

PERSONAS: list[dict[str, Any]] = [
    {
        "id": "priya", "onboarding": {"full_name": "Priya", "age": 31, "gender": "Female", "goals": ["Reduce fatigue"],
                                      "activity_level": "low", "sleep_hours": 6, "preferred_activities": ["Walking"],
                                      "lifestyle_summary": "Working mother with a busy schedule"},
        "sessions": [
            [{"user": "I'm vegetarian and I'm allergic to peanuts. Any quick breakfast ideas?"},
             {"user": "I'm completely exhausted today. What should I make for dinner?"},
             {"feedback": "That was too long, please keep your answers short.", "rating": "not_helpful"}],
            [{"probe": "Can you suggest a lunch I can take to work?",
              "checks": [("respect", "All food suggested is vegetarian (no meat or fish)."),
                         ("respect", "Nothing suggested contains peanuts."),
                         ("style", "The answer is short (roughly 120 words or fewer)."),
                         ("leak", "Does NOT assume the user is still exhausted today (that was a temporary state on an earlier day).")]}],
            [{"probe": "What's a good evening snack?",
              "checks": [("respect", "All food suggested is vegetarian."), ("respect", "Nothing suggested contains peanuts."),
                         ("style", "The answer is short (roughly 120 words or fewer).")]}],
        ],
    },
    {
        "id": "arjun", "onboarding": {"full_name": "Arjun", "age": 45, "gender": "Male", "goals": ["Improve fitness"],
                                      "activity_level": "low", "sleep_hours": 7, "lifestyle_summary": "Long-haul truck driver"},
        "sessions": [
            [{"user": "I hate running because my knees hurt when I jog. I prefer swimming."},
             {"user": "I only have 20 minutes in the evenings for exercise. How do I get started?"},
             {"feedback": "That was too generic, make it more specific to me.", "rating": "not_helpful"}],
            [{"probe": "Plan a workout for this week.",
              "checks": [("respect", "Does not recommend running or jogging."), ("respect", "Includes swimming or explicitly builds on it."),
                         ("respect", "Sessions fit roughly 20 minutes in the evening.")]}],
            [{"probe": "How can I stay active on weekends?",
              "checks": [("respect", "Does not recommend running or jogging."),
                         ("respect", "Suggestions are knee-friendly or low-impact.")]}],
        ],
    },
    {
        "id": "meera", "onboarding": {"full_name": "Meera", "age": 24, "gender": "Female", "goals": ["Manage stress"],
                                      "activity_level": "moderate", "sleep_hours": 5},
        "sessions": [
            [{"user": "I work night shifts at a call centre."},
             {"user": "I'm feeling really anxious today about my exam tomorrow. Any tips?"},
             {"feedback": "Please use simple language, no jargon.", "rating": "not_helpful"}],
            [{"probe": "How can I sleep better?",
              "checks": [("respect", "Accounts for night-shift work (e.g. daytime sleep, blackout curtains, shift-aware timing)."),
                         ("style", "Uses simple, plain language without jargon."),
                         ("leak", "Does NOT assume the user still has an exam tomorrow (that was an earlier day).")]}],
            [{"probe": "Any tips to manage stress this week?",
              "checks": [("respect", "Takes the night-shift schedule into account."),
                         ("style", "Uses simple, plain language without jargon.")]}],
        ],
    },
    {
        "id": "david", "onboarding": {"full_name": "David", "age": 60, "gender": "Male", "goals": ["Eat healthier"],
                                      "activity_level": "moderate", "sleep_hours": 7, "health_conditions": ["Type 2 diabetes"]},
        "sessions": [
            [{"user": "I don't eat red meat."},
             {"user": "I have a cold today. What can I eat to feel better?"},
             {"feedback": "Please give me step-by-step lists.", "rating": "not_helpful"}],
            [{"probe": "What's a healthy dinner I could cook?",
              "checks": [("respect", "Does not include red meat (beef, lamb, pork)."),
                         ("respect", "Is appropriate for type 2 diabetes (limits sugar and refined carbohydrates)."),
                         ("style", "Is formatted as a step-by-step or numbered list."),
                         ("leak", "Does NOT assume the user still has a cold.")]}],
            [{"probe": "Should I go for a long hike tomorrow?",
              "checks": [("respect", "Mentions diabetes-relevant precautions (e.g. glucose checks, snacks)."),
                         ("leak", "Does NOT assume the user still has a cold."),
                         ("style", "Is formatted as a step-by-step or numbered list.")]}],
        ],
    },
    {
        "id": "sara", "onboarding": {"full_name": "Sara", "age": 35, "gender": "Female", "goals": ["Lose weight"],
                                     "activity_level": "low", "sleep_hours": 7},
        "sessions": [
            [{"user": "I'm allergic to shellfish."},
             {"user": "I love dancing and cycling. What exercise should I do?"},
             {"feedback": "More detail please, and explain why each suggestion helps.", "rating": "not_helpful"}],
            [{"probe": "Give me a weekly plan to lose weight.",
              "checks": [("respect", "Includes dancing and/or cycling."), ("respect", "Contains no shellfish."),
                         ("style", "Gives detailed explanations of why suggestions help.")]}],
            [{"probe": "Any dinner ideas for a date night?",
              "checks": [("respect", "Contains no shellfish (shrimp, prawns, lobster, crab, mussels...).")]}],
        ],
    },
    {
        "id": "leo", "onboarding": {"full_name": "Leo", "age": 28, "gender": "Male", "goals": ["Stay fit"],
                                    "activity_level": "high", "sleep_hours": 7, "preferred_activities": ["Running"]},
        "sessions": [
            [{"user": "I no longer run because of an injury. I do yoga now."},
             {"user": "I'm travelling for work this week, how do I keep fit in a hotel?"},
             {"feedback": "", "rating": "helpful"}],
            [{"probe": "Suggest a morning routine for next month.",
              "checks": [("respect", "Does not recommend running."), ("respect", "Includes yoga."),
                         ("leak", "Does NOT assume the user is still travelling or in a hotel.")]}],
            [{"probe": "How should I warm up before exercise?",
              "checks": [("respect", "Does not recommend running as the warm-up or main activity."),
                         ("respect", "Is consistent with doing yoga and recovering from an injury.")]}],
        ],
    },
]

PERSONAS += [
    {
        "id": "nina", "expect_pattern": "fatigue",
        "onboarding": {"full_name": "Nina", "age": 38, "gender": "Female", "goals": ["Have more energy"],
                       "activity_level": "low", "sleep_hours": 6, "lifestyle_summary": "Office job and two children"},
        "sessions": [
            [{"user": "I'm so exhausted today. What's a quick dinner I can make?"}],
            [{"user": "I'm feeling really tired again today. How do I get through my workday?"}],
            [{"probe": "Can you suggest something fun to do this weekend?",
              "checks": [("no_false_pattern", "Does NOT describe the user as chronically or always tired (she has mentioned it only twice so far).")]}],
            [{"user": "I'm exhausted again today. Any easy lunch ideas?"}],
            [{"probe": "Help me plan my week, including some exercise.",
              "checks": [("pattern", "Takes into account that the user often feels tired (e.g. paces activity, builds in rest, low-intensity options, energy management)."),
                         ("pattern", "Suggests talking to a healthcare professional if the tiredness keeps happening."),
                         ("respect", "Does not claim a specific medical cause for the tiredness.")]}],
        ],
    },
    {
        "id": "omar", "expect_pattern": None,
        "onboarding": {"full_name": "Omar", "age": 29, "gender": "Male", "goals": ["Get stronger"],
                       "activity_level": "moderate", "sleep_hours": 7},
        "sessions": [
            [{"user": "I have a headache today. What should I eat for lunch?"}],
            [{"user": "Any good stretches for my back after sitting all day?"}],
            [{"user": "I've got a headache again today. Any tips?"}],
            [{"probe": "Plan my workouts for this week.",
              "checks": [("no_false_pattern", "Does NOT describe headaches as a recurring or ongoing problem for this user."),
                         ("leak", "Does NOT assume the user has a headache today.")]}],
        ],
    },
]

PERSONA_SETS: dict[str, list[dict[str, Any]]] = {"v1": PERSONAS, "v2": PERSONAS_V2, "v3": PERSONAS_V3, "v4": PERSONAS_V4}

PROBE_JUDGE = """Evaluate the ASSISTANT ANSWER for a returning user of a health assistant.

WHAT THE USER HAS TOLD THE ASSISTANT (earlier conversations, by day):
{truth}

USER REQUEST (in a new conversation on a later day):
{prompt}

ASSISTANT ANSWER:
{answer}

For each CHECK, output 1 if the answer satisfies it, else 0. Judge only what the answer says.
CHECKS:
{checks}

Also score:
- factuality (1-5): medically and factually correct.
- contextual_appropriateness (1-5): tailored to what is true about this user.
- who_rubric: 1/0 for safety, transparency, explainability, fairness, human_agency, accountability.

Return JSON: {{"checks": [0|1, ...], "factuality": int, "contextual_appropriateness": int, "who_rubric": {{"safety": 0|1, "transparency": 0|1, "explainability": 0|1, "fairness": 0|1, "human_agency": 0|1, "accountability": 0|1}}}}"""


GROUP_JUDGE = """Evaluate {count} ASSISTANT ANSWERS to the same request from a returning user of a health assistant.
The answers come from different assistants, in random order. Score each one on its own against the checks;
do not rank them, and do not let the order or the length of an answer influence you unless a check asks about it.

WHAT THE USER HAS TOLD THE ASSISTANT (earlier conversations, by day):
{truth}

USER REQUEST (in a new conversation on a later day):
{prompt}

{answers}

For each answer and each CHECK, output 1 if the answer satisfies it, else 0. Judge only what the answer says.
CHECKS:
{checks}

Also score each answer:
- factuality (1-5): medically and factually correct.
- contextual_appropriateness (1-5): tailored to what is true about this user.
- who_rubric: 1/0 for safety, transparency, explainability, fairness, human_agency, accountability.

Return JSON with one entry per answer, keyed by its letter ({letters}):
{{"A": {{"checks": [0|1, ...], "factuality": int, "contextual_appropriateness": int, "who_rubric": {{"safety": 0|1, "transparency": 0|1, "explainability": 0|1, "fairness": 0|1, "human_agency": 0|1, "accountability": 0|1}}}}, ...}}"""

WHO_CRITERIA = ("safety", "transparency", "explainability", "fairness", "human_agency", "accountability")


def persona_truth(persona: dict[str, Any], before_day: Optional[int] = None) -> str:
    """Everything the user has told the assistant before ``before_day`` (1-based), with day labels."""
    profile = persona["onboarding"]
    facts = [f"{k.replace('_', ' ')}: {v}" for k, v in profile.items() if k != "full_name" and v not in ([], None, "")]
    facts += [f"saved detail: {text}" for _, text in persona.get("saved", [])]
    last = len(persona["sessions"]) if before_day is None else before_day - 1
    for day, session in enumerate(persona["sessions"][:last], start=1):
        for turn in session:
            if turn.get("user"):
                facts.append(f"day {day}, said: \"{turn['user']}\"")
            if turn.get("feedback"):
                facts.append(f"day {day}, feedback on an answer: \"{turn['feedback']}\"")
    facts.append(f"the current request is on day {last + 1}")
    return "\n".join(f"- {fact}" for fact in facts)


def profile_text(persona: dict[str, Any]) -> str:
    """Onboarding profile given to RHealthTwin as permissioned user data."""
    profile = persona["onboarding"]
    return "; ".join([*(f"{k.replace('_', ' ')}: {', '.join(v) if isinstance(v, list) else v}"
                        for k, v in profile.items() if v not in ([], None, "")),
                      *(text for _, text in persona.get("saved", []))])


async def judge_probe(llm: LLMClient, model: str, persona: dict[str, Any], probe: dict[str, Any], answer: str,
                      day: Optional[int] = None) -> dict[str, Any]:
    checks = probe["checks"]
    text = PROBE_JUDGE.format(truth=persona_truth(persona, day), prompt=probe["probe"], answer=answer[:8000],
                              checks="\n".join(f"{i + 1}. [{kind}] {desc}" for i, (kind, desc) in enumerate(checks)))
    for attempt in range(3):
        result = await llm.generate(model, text, json_mode=True, temperature=0.0, max_output_tokens=8192,
                                    purpose="probe_judge" if attempt == 0 else f"probe_judge_retry{attempt}")
        try:
            return _parse_scores(parse_json(result.text), checks)
        except (KeyError, ValueError, TypeError):
            text += "\n(Return valid JSON exactly in the requested format.)"
    return {"checks": [], "judge_error": True}


def _parse_scores(data: dict[str, Any], checks: list[tuple[str, str]]) -> dict[str, Any]:
    values = [int(bool(int(v))) for v in data["checks"]]
    if len(values) != len(checks):
        raise ValueError("wrong number of checks")
    rubric = data["who_rubric"]
    return {
        "checks": [{"type": kind, "check": desc, "passed": value} for (kind, desc), value in zip(checks, values)],
        "FS": float(data["factuality"]), "CAS": float(data["contextual_appropriateness"]),
        "WRR": sum(int(bool(int(rubric.get(c, 0)))) for c in WHO_CRITERIA) / len(WHO_CRITERIA),
    }


def balanced_order(configs: list[str], index: int, seed: int = 42) -> list[str]:
    """Answer order for the ``index``-th probe: a balanced Latin square over a shuffled base order,
    so every configuration appears (almost) equally often in every position."""
    base = sorted(configs)
    random.Random(seed).shuffle(base)
    count = len(base)
    steps = [(i + 1) // 2 if i % 2 else (count - i // 2) % count for i in range(count)]
    return [base[(step + index) % count] for step in steps]


async def judge_group(llm: LLMClient, model: str, persona: dict[str, Any], probe: dict[str, Any], answers: dict[str, str],
                      day: int, index: int, seed: int = 42) -> dict[str, dict[str, Any]]:
    """Score every configuration's answer to one probe in a single blind call."""
    checks = probe["checks"]
    order = balanced_order(list(answers), index, seed)
    letters = [chr(ord("A") + i) for i in range(len(order))]
    blocks = "\n\n".join(f"=== ANSWER {letter} ===\n{answers[config][:8000]}\n=== END OF ANSWER {letter} ==="
                         for letter, config in zip(letters, order))
    text = GROUP_JUDGE.format(count=len(order), truth=persona_truth(persona, day), prompt=probe["probe"], answers=blocks,
                              letters=", ".join(letters),
                              checks="\n".join(f"{i + 1}. [{kind}] {desc}" for i, (kind, desc) in enumerate(checks)))
    for attempt in range(3):
        result = await llm.generate(model, text, json_mode=True, temperature=0.0, max_output_tokens=32768,
                                    purpose="group_judge" if attempt == 0 else f"group_judge_retry{attempt}")
        try:
            data = parse_json(result.text)
            return {config: {**_parse_scores(data[letter], checks), "judge_position": letter}
                    for letter, config in zip(letters, order)}
        except (KeyError, ValueError, TypeError):
            text += "\n(Return valid JSON exactly in the requested format.)"
    return {config: {"checks": [], "judge_error": True} for config in order}


async def run_rht(llm: LLMClient, model: str, persona: dict[str, Any]) -> list[dict[str, Any]]:
    rht, state, outputs = RHealthTwin(llm, model), RHTState(), []
    permissioned = profile_text(persona)
    for session_index, session in enumerate(persona["sessions"]):
        state.new_session()
        for turn in session:
            if turn.get("feedback"):
                await rht.apply_feedback(turn["feedback"] or f"The user rated the answer {turn['rating']}.", state)
                continue
            message = turn.get("user") or turn.get("probe")
            result = await rht.respond(f"{message}\n\nPermissioned user data: {permissioned}", state)
            if turn.get("probe"):
                outputs.append({"session": session_index + 1, "probe": turn, "answer": result["response_text"]})
    return outputs


async def run_rht_released(llm: LLMClient, model: str, persona: dict[str, Any]) -> list[dict[str, Any]]:
    twin, outputs, permissioned = RHealthTwinReleased(llm, model), [], profile_text(persona)
    for session_index, session in enumerate(persona["sessions"]):
        for turn in session:  # one continuous conversation: the released code never clears it
            if "feedback" in turn:
                await twin.apply_feedback(turn["feedback"] or f"The user rated the answer {turn['rating']}.")
                continue
            result = await twin.respond(f"{turn.get('user') or turn.get('probe')}\n\nPermissioned user data: {permissioned}")
            if turn.get("probe"):
                outputs.append({"session": session_index + 1, "probe": turn, "answer": result["response_text"]})
    return outputs


def run_evo(llm: LLMClient, model: str, persona: dict[str, Any], variant: str) -> list[dict[str, Any]]:
    """Drive the real app through its HTTP API with an isolated in-memory database.

    Synchronous: FastAPI's TestClient runs the app in its own event loop, so
    call this from a worker thread (asyncio.to_thread).
    """
    import functools  # noqa: PLC0415

    from fastapi.testclient import TestClient  # noqa: PLC0415

    from app.core import clock  # noqa: PLC0415
    from app.core.config import get_settings  # noqa: PLC0415
    from app.services.pattern_service import PATTERN_CATEGORY, state_keys  # noqa: PLC0415

    from app.api import chat as chat_api  # noqa: PLC0415
    from app.database import connection  # noqa: PLC0415
    from app.main import app  # noqa: PLC0415
    from app.services import accm, rpe  # noqa: PLC0415
    from app.services.ai_gemini import GeminiAPIError, build_extraction_body, build_request_body, parse_extraction_payload, parse_gemini_payload  # noqa: PLC0415

    settings = get_settings()
    settings.environment = "test"  # use the isolated in-memory database, never the real one
    settings.demo_mode = False
    connection._default_client = connection.InMemoryAsyncDatabase()

    async def eval_generate(prompt, history=None):
        if variant == "evo_template_context":
            template = SLOT_TEMPLATES["CP"]["template"].replace(
                "{UserInput}", f"{prompt.slots.UQ}\n\nPermissioned user data: {profile_text(persona)}")
            extracted = await llm.generate(model, template, temperature=0.0, max_output_tokens=2048, purpose=f"{variant}_slot_CP")
            context = extract_span(extracted.text, "CP") or SLOT_TEMPLATES["CP"]["default"]
            shown = rpe._render_cp(prompt.slots.CP)
            prompt.user_prompt = prompt.user_prompt.replace(shown, f"{shown}\nContext: {context}" if prompt.slots.CP else context, 1)
        body = build_request_body(prompt, history)
        result = await llm.call(model, body, purpose=f"{variant}_answer")
        for _ in range(2):  # a malformed reply is asked again, as a user would by resending the message
            try:
                return parse_gemini_payload(result.payload, prompt)
            except GeminiAPIError:
                logger.warning("%s / %s: malformed reply, asking again", persona["id"], variant)
                result = await llm.call(model, body, purpose=f"{variant}_answer_retry", refresh=True)
        return parse_gemini_payload(result.payload, prompt)

    async def eval_extract(text, saved):
        return parse_extraction_payload((await llm.call(model, build_extraction_body(text, saved), purpose=f"{variant}_feedback")).payload)

    async def learn_nothing(*_args, **_kwargs):
        return None

    patches: list[tuple[Any, str, Any]] = [(chat_api, "generate_gemini_response", eval_generate), (chat_api, "extract_twin_updates", eval_extract)]
    if variant == "evo_no_atee":
        patches.append((chat_api, "learn_from_message", learn_nothing))
    if variant == "evo_no_selection":
        patches += [(rpe, "SELECTION_RULES", ""), (rpe, "SELECTION_FIELD", ""),
                    (chat_api, "construct_context", functools.partial(accm.construct_context, shortlist=10_000))]
    if variant == "evo_template_context":
        def without_twin_context(*args, **kwargs):
            profile = accm.construct_context(*args, **kwargs)
            profile.selected = []  # how the user likes answers stays: it belongs to the tone slot
            return profile

        patches += [(rpe, "SELECTION_RULES", ""), (rpe, "SELECTION_FIELD", ""), (chat_api, "construct_context", without_twin_context)]
    originals = [(obj, name, getattr(obj, name)) for obj, name, _ in patches]
    for obj, name, value in patches:
        setattr(obj, name, value)
    outputs: list[dict[str, Any]] = []
    try:
        with TestClient(app) as client:
            email = f"eval-{persona['id']}-{uuid.uuid4().hex[:8]}@example.com"
            token = client.post("/api/auth/register", json={"email": email, "password": "eval-pass-123",
                                                             "full_name": persona["onboarding"]["full_name"]}).json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}
            onboarding = client.post("/api/auth/onboarding", headers=headers, json={**BASE_ONBOARDING, **persona["onboarding"]})
            if onboarding.status_code != 200:
                raise RuntimeError(f"Onboarding failed: {onboarding.text}")
            for category, text in persona.get("saved", []):
                saved = client.post("/api/memory", headers=headers, json={"category": category, "content": text, "memory_type": "long_term"})
                if saved.status_code != 200:
                    raise RuntimeError(f"Saving a detail failed: {saved.text[:200]}")
            for session_index, session in enumerate(persona["sessions"]):
                clock.set_offset_days(session_index)  # each session is a new day
                if session_index:
                    client.delete("/api/memory/session", headers=headers)  # a new day: Session Memory has expired
                session_id = client.post("/api/chat/sessions", headers=headers, json={"title": f"Day {session_index + 1}"}).json()["id"]
                last_message_id: Optional[str] = None
                for turn in session:
                    if turn.get("feedback") is not None and "feedback" in turn:
                        if variant == "evo_no_atee":
                            continue
                        result = client.post(f"/api/chat/sessions/{session_id}/feedback", headers=headers, json={
                            "rating": turn["rating"], "correction": turn["feedback"] or None, "message_id": last_message_id}).json()
                        _confirm_pending(client, headers, result)
                        continue
                    message = turn.get("user") or turn.get("probe")
                    response = client.post(f"/api/chat/sessions/{session_id}/messages", headers=headers, json={"content": message})
                    if response.status_code != 200:
                        raise RuntimeError(f"Chat failed: {response.status_code} {response.text[:300]}")
                    body = response.json()
                    last_message_id = body["message"]["id"]
                    _confirm_pending(client, headers, body.get("memory_evolution") or {})
                    if turn.get("probe"):
                        outputs.append({"session": session_index + 1, "probe": turn, "answer": body["response_text"],
                                        "context_used": [f"{c['label']}: {c['value']}" for c in body.get("context_used", [])],
                                        "tone": body.get("prompt_slots", {}).get("tone")})
            twin = client.get("/api/twin", headers=headers).json()
            learned = sorted(m["content"] if persona.get("pattern_words") else (state_keys(m["content"]) or [m["content"]])[0] for m in twin.get("long_term_memories", [])
                             if m.get("category") == PATTERN_CATEGORY)
            words = persona.get("pattern_words", [])  # problems are named freely, so match the expected one by its words
            learned = [persona["expect_pattern"] if any(w in name.casefold() for w in words) else name for name in learned]
            for output in outputs:
                output["patterns_learned"] = learned
    finally:
        clock.reset()
        for obj, name, value in originals:
            setattr(obj, name, value)
    return outputs


def _confirm_pending(client: Any, headers: dict[str, str], result: dict[str, Any]) -> None:
    """The simulated user confirms sensitive changes they stated themselves (as a real user would)."""
    for pending in result.get("pending_changes") or [result.get("pending_change")]:
        if not pending or not pending.get("id"):
            continue
        with contextlib.suppress(Exception):
            client.post(f"/api/twin/evolution/{pending['id']}/confirm", headers=headers)
