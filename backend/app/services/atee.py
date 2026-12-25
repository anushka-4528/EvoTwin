"""Adaptive Twin Evolution Engine (ATEE).

RHealthTwin (Algorithm 3) turns feedback into an intent and rewrites the slot
templates of the prompt engine. EvoHealthTwin instead evolves the user's
digital twin, so the change persists across sessions and every later prompt
benefits from it. The feedback loop has six steps (Fig. 3, section 8):

8.1 User feedback      rating (helpful / not helpful) plus optional free text
8.2 Semantic analysis  split the text into clauses and extract intents and entities
8.3 Memory classification  long-term (persistent) vs session (temporary)
8.4 Importance scoring     how much the new fact should weigh in ranking
8.5 Memory update      add / reinforce / replace / archive, resolving conflicts
8.6 Twin evolution     reinforce or weaken the context used in the rated answer,
                       bump the twin version and log every change
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import Any, Optional

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import HTTPException

from app.services.memory_service import create_memory, sync_vector_index_entry
from app.services.pattern_service import PATTERN_CATEGORY, observe_states, resolve_pattern, state_keys
from app.services.semantic import detect_topics

TEMPORAL_CUES = re.compile(r"\b(today|tonight|right now|this (?:morning|afternoon|evening|week)|currently|at the moment|yesterday|lately|these days)\b", re.I)
PERSISTENT_CUES = re.compile(r"\b(always|never|every (?:day|week|morning|night)|usually|in general|anymore|any more|generally)\b", re.I)
STRONG_CUES = re.compile(r"\b(hate|never|always|really|can't stand|cannot stand|seriously)\b", re.I)
TRAILING_FILLERS = re.compile(r"\s+(?:either|too|as well|also|anymore|any more|though|please)$", re.I)

ALLERGY = re.compile(r"\b(?:i(?:'m| am)\s+)?allergic to\s+([^.!?;,]+)", re.I)
DIET = re.compile(r"\bi(?:'m| am)\s+(?:a\s+|now\s+)?(vegetarian|vegan|pescatarian|gluten[- ]free|lactose[- ]intolerant|halal|kosher|keto)\b", re.I)
NOT_DIET = re.compile(r"\bi(?:'m| am)\s+(?:not|no longer)\s+(?:a\s+)?(vegetarian|vegan|pescatarian|keto)\b", re.I)
FOOD_AVERSION = re.compile(r"\b(?:i\s+)?(?:don't|do not|can't|cannot|never|won't)\s+eat\s+([^.!?;,]+)", re.I)
NO_LONGER = re.compile(r"\b(?:i\s+)?(?:no longer|don't|do not)\s+(?:do\s+|go\s+|like\s+|enjoy\s+|eat\s+)?([a-z][^.!?;,]*?)\s+(?:anymore|any more)\b|\bi\s+(?:stopped|quit|gave up)\s+([^.!?;,]+)", re.I)
# "I no longer run", "I'm no longer cycling" (activities only; "no longer eat ..." needs confirmation).
NO_LONGER_ACTIVITY = re.compile(r"\bi(?:'m| am)?\s+no longer\s+(?:do\s+|go\s+|like\s+|enjoy\s+|doing\s+|going\s+)?([a-z][^.!?;,]*)", re.I)
# "I started swimming twice a week", "I've taken up yoga", "I now swim", "I do yoga now".
STARTED_ACTIVITY = re.compile(
    r"\bi(?:'ve| have)?\s+(?:just\s+|recently\s+)?(?:started|begun|began|taken up|took up)\s+(?:to\s+)?(?:doing\s+|do\s+|going\s+|go\s+)?([a-z][^.!?;,]*)"
    r"|\bi\s+now\s+(?:do\s+|go\s+)?([a-z][^.!?;,]*)"
    r"|\bi\s+(?:do|go)\s+([a-z][^.!?;,]*?)\s+now\b", re.I)
# Reasons, frequency and timing around an activity ("twice a week", "because of an injury").
ACTIVITY_DETAIL = re.compile(
    r"\s+(?:because|since|due to|after|as|when|while|so|and|but|with|for|at|on|in|once|twice|(?:\d+|two|three|four|five|six|seven)\s+(?:times|days)"
    r"|every|each|daily|weekly|regularly|again|today|this|last|now)\b.*$", re.I)
NOT_ACTIVITY = re.compile(
    r"\b(?:run(?:ning)?\s+(?:out|late|into|errands|(?:a|an|the|my|our)\s+(?:\w+\s+)?(?:business|company|shop|store|team|project|household))"
    r"|train(?:ing)?\s+(?:as|to be|to become|new|staff|people))\b", re.I)
GOAL = re.compile(r"\b(?:my (?:main )?goal is(?: to)?|i want to|i'm trying to|i am trying to|i'd like to|i would like to|i need to)\s+([^.!?;]+)", re.I)
TIME_LIMIT = re.compile(r"\bi (?:only )?have (?:about |around )?(\d+\s*(?:min(?:ute)?s?|hours?))\b[^.!?;]*", re.I)
SCHEDULE = re.compile(r"\bi (?:work|do)\s+(night shifts?|shifts?|long hours|nights|from home|night duty)\b", re.I)
AVOID = re.compile(r"\b(?:i\s+)?(?:do not like|don't like|dislike|avoid|hate|can't stand|cannot stand|don't enjoy|do not enjoy)\s+(?:doing\s+|going\s+)?([^.!?;,]+)", re.I)
PREFER = re.compile(r"\b(?:i\s+)?(?:prefer|love|enjoy|(?<!don't )(?<!do not )(?<!n't )like)\s+(?:doing\s+|going\s+)?([^.!?;,]+)", re.I)
STATE = re.compile(r"\bi(?:'m| am| feel| have been| was)\s+(?:feeling\s+)?(?:so\s+|really\s+|very\s+|quite\s+|a bit\s+)?(tired|exhausted|stressed|anxious|sick|unwell|sore|busy|travell?ing|injured|low|sad|overwhelmed|fine|better|ill)\b[^.!?;]*", re.I)

COMMUNICATION = [
    (re.compile(r"\b(too long|shorter|more brief|be brief|concise|less text|too much text|tl;?dr)\b", re.I), "Short and concise"),
    (re.compile(r"\b(too generic|more specific|more personal|not personal)\b", re.I), "Specific to my situation, not generic"),
    (re.compile(r"\b(simpler|too complicated|too technical|plain language|easier words|jargon)\b", re.I), "Simple, plain language"),
    (re.compile(r"\b(more detail|more details|explain more|too short|more depth|elaborate)\b", re.I), "More detailed explanations"),
    (re.compile(r"\b(bullet points?|step[- ]by[- ]step|as a list|numbered)\b", re.I), "Step-by-step lists"),
    (re.compile(r"\b(friendlier|more friendly|less formal|too formal|too robotic)\b", re.I), "Friendly and informal"),
]

# kind -> (memory category, default memory type, base importance, profile list field)
KINDS: dict[str, tuple[str, str, float, Optional[str]]] = {
    "allergy": ("allergy", "long_term", 1.0, "allergies"),
    "diet": ("dietary_preference", "long_term", 0.8, "dietary_preferences"),
    "food_aversion": ("food_aversion", "long_term", 0.75, None),
    "activity_preference": ("preferred_activities", "long_term", 0.75, "preferred_activities"),
    "activity_aversion": ("avoided_activities", "long_term", 0.85, "avoided_activities"),
    "preference": ("preference", "long_term", 0.6, None),
    "dislike": ("dislike", "long_term", 0.6, None),
    "goal": ("goal", "long_term", 0.8, "goals"),
    "constraint": ("constraint", "long_term", 0.7, None),
    "communication": ("communication_preference", "long_term", 0.7, None),
    "state": ("state", "session", 0.55, None),
    "note": ("current_feedback", "session", 0.5, None),
}
OPPOSITE = {"preferred_activities": "avoided_activities", "avoided_activities": "preferred_activities",
            "preference": "dislike", "dislike": "preference"}
PROFILE_OPPOSITE = {"preferred_activities": "avoided_activities", "avoided_activities": "preferred_activities"}
SAFETY_CATEGORIES = {"allergy", "health_condition", "medication", "women_health", "health_measurement", "health_pattern"}
HEALTH_CATEGORIES = {"allergy"}
SESSION_TTL = timedelta(hours=24)


@dataclass
class FeedbackSignal:
    kind: str
    category: str
    value: str
    memory_type: str
    importance: float
    confidence: float
    profile_field: Optional[str]
    clause: str
    negate: bool = False


def _tidy(value: str) -> str:
    value = TRAILING_FILLERS.sub("", value.strip(" .\t\n\"'")).strip()
    value = re.sub(r"^(?:to|the|a|an|doing)\s+", "", value, flags=re.I).strip()
    value = value[:80]
    return value[:1].upper() + value[1:] if value else value


def _activity_in(match: Optional[re.Match[str]]) -> Optional[str]:
    """The bare activity named in a match ("swimming twice a week" -> "swimming"), or None."""
    value = next((group for group in match.groups() if group), "") if match else ""
    if not value or NOT_ACTIVITY.search(value):
        return None
    value = ACTIVITY_DETAIL.sub("", value).strip()
    return value if "activity" in detect_topics(value) else None


def _clauses(text: str) -> list[str]:
    parts = re.split(r"[.!?;\n]+|\s+but\s+|,\s*(?=i\b)|\s+and\s+(?=i\b)", text, flags=re.I)
    return [part.strip() for part in parts if part and part.strip()]


# ---------------------------------------------------------------- 8.2 ------
def analyse_feedback(text: str) -> list[FeedbackSignal]:
    """Semantic analysis: extract intents and entities from free-text feedback."""
    raw: list[tuple[str, str, str, bool]] = []  # (kind, value, clause, negate)
    for clause in _clauses(text):
        matched = False
        for pattern, preference in COMMUNICATION:
            if pattern.search(clause):
                raw.append(("communication", preference, clause, False))
                matched = True
        if matched:
            continue
        if m := ALLERGY.search(clause):
            raw.append(("allergy", m.group(1), clause, False))
            continue
        if m := NOT_DIET.search(clause):
            raw.append(("diet", m.group(1), clause, True))
            continue
        if m := DIET.search(clause):
            raw.append(("diet", m.group(1), clause, False))
            continue
        if m := FOOD_AVERSION.search(clause):
            raw.append(("food_aversion", m.group(1), clause, False))
            continue
        if m := NO_LONGER.search(clause):
            value = m.group(1) or m.group(2)
            kind = "activity_preference" if "activity" in detect_topics(value) else "goal"
            raw.append((kind, value, clause, True))
            continue
        # The bare activity is passed as the clause, so "started yoga this week" stays a lasting fact.
        if activity := _activity_in(NO_LONGER_ACTIVITY.search(clause)):
            raw.append(("activity_preference", activity, activity, True))
            continue
        if activity := _activity_in(STARTED_ACTIVITY.search(clause)):
            raw.append(("activity_preference", activity, activity, False))
            continue
        if m := GOAL.search(clause):
            raw.append(("goal", m.group(1), clause, False))
            continue
        if m := TIME_LIMIT.search(clause):
            raw.append(("constraint", f"Only has {m.group(1)} {clause[m.end(1):m.end()].strip()}".strip(), clause, False))
            continue
        if m := SCHEDULE.search(clause):
            raw.append(("constraint", f"Works {m.group(1)}", clause, False))
            continue
        if m := AVOID.search(clause):
            value = m.group(1)
            topics = detect_topics(value)
            kind = "activity_aversion" if "activity" in topics else "food_aversion" if "nutrition" in topics else "dislike"
            raw.append((kind, value, clause, False))
            continue
        if m := PREFER.search(clause):
            value = m.group(1)
            kind = "activity_preference" if "activity" in detect_topics(value) else "preference"
            raw.append((kind, value, clause, False))
            continue
        if m := STATE.search(clause):
            raw.append(("state", m.group(0), clause, False))
            continue
        if TEMPORAL_CUES.search(clause):
            raw.append(("state", clause, clause, False))

    signals: list[FeedbackSignal] = []
    for kind, value, clause, negate in raw:
        value = _tidy(value) if kind not in {"state", "constraint"} else value.strip()[:120]
        if not value:
            continue
        category, memory_type, importance, profile_field = KINDS[kind]
        signals.append(FeedbackSignal(kind=kind, category=category, value=value, memory_type=memory_type,
                                      importance=importance, confidence=0.9, profile_field=profile_field,
                                      clause=clause, negate=negate))
    return signals


# ------------------------------------------------------------ 8.3 / 8.4 -----
def classify_and_score(signals: list[FeedbackSignal], rating: str) -> list[FeedbackSignal]:
    for signal in signals:
        if signal.kind in {"allergy", "diet", "communication"} or signal.negate:
            signal.memory_type = "long_term"
        elif PERSISTENT_CUES.search(signal.clause):
            signal.memory_type = "long_term"
        elif TEMPORAL_CUES.search(signal.clause):
            signal.memory_type = "session"
        if signal.memory_type == "session":
            signal.profile_field = None
            signal.category = "state" if signal.kind == "state" else signal.category
        importance = signal.importance
        if rating == "not_helpful":
            importance += 0.1  # a correction to a poor answer is highly informative
        if STRONG_CUES.search(signal.clause):
            importance += 0.05
        signal.importance = round(min(1.0, importance), 2)
    return signals


QUESTION_START = re.compile(r"^(?:what|how|should|can|could|would|is|are|do|does|did|why|when|where|which|any|will|may)\b", re.I)


def learnable_statements(message: str) -> str:
    """Statements in a chat message that the twin should learn from.

    Questions ("what should I eat today?") and remarks with no extractable
    fact are dropped, so ordinary questions never become memories. A
    temporary state is kept only when it is stated explicitly ("I'm tired").
    """
    kept: list[str] = []
    for raw in re.split(r"(?<=[.!?;\n])\s+", message.strip()):
        for clause in re.split(r",\s*", raw) if raw.rstrip().endswith("?") else _clauses(raw):
            clause = clause.strip(" ?")
            if QUESTION_START.match(clause):
                continue
            signals = analyse_feedback(clause)
            if any(sig.kind != "note" and (sig.kind != "state" or STATE.search(clause) or state_keys(clause)) for sig in signals) \
                    or classify_feedback(clause).get("pending_change"):  # e.g. "I switched to vegan"
                kept.append(clause)
    return ". ".join(kept)


def classify_feedback(text: str) -> dict[str, Any]:
    signals = analyse_feedback(text)
    activity_changes = []
    preferred = set()
    avoided = set()
    for signal in signals:
        if signal.negate:
            continue  # "I don't run anymore" removes a preference; it must not be read as liking it
        if signal.kind == "activity_preference":
            activity_changes.append({"category": "preferred_activities", "activity": signal.value})
            preferred.add(signal.value.casefold())
        elif signal.kind == "activity_aversion":
            activity_changes.append({"category": "avoided_activities", "activity": signal.value})
            avoided.add(signal.value.casefold())

    if preferred.intersection(avoided):
        return {
            "classification": "contradiction",
            "memory_type": None,
            "activity_changes": [],
            "pending_change": None,
            "clarification_required": "That feedback contains conflicting activity preferences. Which should I remember?",
        }
    if activity_changes:
        return {
            "classification": "preference_correction",
            "memory_type": "long_term",
            "activity_changes": activity_changes,
            "pending_change": None,
            "clarification_required": None,
        }

    allergy_correction = re.search(
        r"\b(?:not allergic to|no longer allergic to|don't have an allergy to|do not have an allergy to)\s+([^.!?;,]+)",
        text,
        re.I,
    )
    if allergy_correction:
        value = _tidy(allergy_correction.group(1))
        return {
            "classification": "sensitive_correction",
            "memory_type": None,
            "activity_changes": [],
            "pending_change": {
                "category": "allergies",
                "operation": "remove",
                "value": value,
                "requires_confirmation": True,
            },
            "clarification_required": None,
        }
    if re.search(r"\b(?:allerg(?:y|ic)|allergies)\b", text, re.I) and re.search(
        r"\b(?:no longer|don't|do not|not|never|anymore)\b", text, re.I,
    ):
        return {
            "classification": "needs_clarification",
            "memory_type": None,
            "activity_changes": [],
            "pending_change": None,
            "clarification_required": "Which allergy should be corrected?",
        }

    diet_change = re.search(
        r"\bno longer eat\s+([^.!?;,]+)|\b(?:switched to|now follow)\s+(?:a\s+)?(vegan|vegetarian|pescatarian|keto)\b",
        text,
        re.I,
    )
    if diet_change:
        food = diet_change.group(1)
        diet = diet_change.group(2)
        value = f"Avoid {food.strip()}" if food else _tidy(diet)
        return {
            "classification": "persistent_lifestyle_change",
            "memory_type": None,
            "activity_changes": [],
            "pending_change": {
                "category": "dietary_preferences",
                "action": "add",
                "value": value,
                "requires_confirmation": True,
            },
            "clarification_required": None,
        }

    if re.search(r"\b(headache|pain|soreness|nausea|fatigue|dizziness|low energy)\b", text, re.I) and (
        TEMPORAL_CUES.search(text) or re.search(r"\b(?:have|had|feel|feeling)\b", text, re.I)
    ):
        return {
            "classification": "temporary_circumstance",
            "memory_type": "session",
            "activity_changes": [],
            "session_memory": {
                "category": "symptom",
                "content": text.strip(),
                "expiry": timedelta(hours=24),
                "confidence": 0.75,
            },
            "pending_change": None,
        }

    general_feedback = bool(re.search(r"\b(irrelevant|not helpful|unhelpful|too generic)\b", text, re.I))
    return {
        "classification": "general_feedback" if general_feedback else "unclassified",
        "memory_type": None,
        "activity_changes": [],
        "pending_change": None,
    }


async def resolve_evolution_change(
    db: Any,
    user_id: str,
    event_id: str,
    *,
    confirmed: bool,
) -> dict[str, Any]:
    try:
        object_id = ObjectId(event_id)
    except InvalidId as exc:
        raise HTTPException(status_code=404, detail="Proposed change not found") from exc

    event = await db.twin_history.find_one({
        "_id": object_id,
        "user_id": user_id,
        "event_type": "evolution_proposed",
        "status": "pending",
    })
    if not event:
        raise HTTPException(status_code=404, detail="Proposed change not found")

    if event.get("category") == PATTERN_CATEGORY:
        return await resolve_pattern(db, user_id, event, confirmed)

    now = datetime.utcnow()
    if not confirmed:
        await db.twin_history.update_one({"_id": object_id}, {"$set": {
            "status": "rejected",
            "confirmation_received": False,
            "resolved_at": now,
            "summary": "A proposed profile change was declined.",
        }})
        return {"status": "rejected"}

    field = event["category"]
    operation = event.get("operation", "add")
    if field not in {"allergies", "dietary_preferences", "preferred_activities", "avoided_activities"} or operation not in {"add", "remove"}:
        raise HTTPException(status_code=400, detail="Unsupported profile change")

    try:
        user_object_id = ObjectId(user_id)
    except InvalidId as exc:
        raise HTTPException(status_code=401, detail="Invalid user token") from exc
    user = await db.users.find_one({"_id": user_object_id})
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    value = str(event["new_value"])
    values = list(user.get(field) or [])
    if operation == "add":
        if not any(str(item).casefold() == value.casefold() for item in values):
            values.append(value)
    else:
        values = [item for item in values if str(item).casefold() != value.casefold()]
    profile_updates = {field: values}

    activity_fields = {"preferred_activities", "avoided_activities"}
    if field in activity_fields:
        opposite = "avoided_activities" if field == "preferred_activities" else "preferred_activities"
        opposite_values = [item for item in (user.get(opposite) or []) if str(item).casefold() != value.casefold()]
        profile_updates[opposite] = opposite_values

    await db.users.update_one({"_id": user_object_id}, {"$set": profile_updates})
    twin = await db.digital_twins.find_one({"user_id": user_id})
    version_before = int(twin.get("version", 1)) if twin else int(event.get("version_before", 1))
    if twin:
        profile = dict(twin.get("profile") or {})
        profile.update(profile_updates)
        await db.digital_twins.update_one({"_id": twin["_id"]}, {"$set": {
            "profile": profile,
            "updated_at": now,
            "version": version_before + 1,
        }})

    category = {
        "preferred_activities": "preferred_activity",
        "avoided_activities": "avoided_activity",
        "allergies": "allergy",
        "dietary_preferences": "dietary_preference",
    }[field]
    async for memory in db.memories.find({"user_id": user_id, "active": True}):
        if memory.get("content", "").casefold() != value.casefold():
            continue
        if memory.get("category") == category and operation == "remove":
            memory.update({"active": False, "vector_sync_status": "pending_delete"})
            await db.memories.update_one({"_id": memory["_id"]}, {"$set": {
                "active": False,
                "updated_at": now,
                "vector_sync_status": "pending_delete",
            }})
            await sync_vector_index_entry(db, memory)
        elif field in activity_fields and memory.get("category") in {"preferred_activity", "avoided_activity"} and memory.get("category") != category:
            memory.update({"active": False, "vector_sync_status": "pending_delete"})
            await db.memories.update_one({"_id": memory["_id"]}, {"$set": {
                "active": False,
                "updated_at": now,
                "vector_sync_status": "pending_delete",
            }})
            await sync_vector_index_entry(db, memory)

    if operation == "add":
        await create_memory(user_id, {
            "category": category,
            "content": value,
            "memory_type": "long_term",
            "source": "confirmed_chat_feedback",
            "confidence": float(event.get("confidence", 0.8)),
            "importance": 0.8,
        })

    await db.twin_history.update_one({"_id": object_id}, {"$set": {
        "status": "confirmed",
        "confirmation_received": True,
        "resolved_at": now,
        "version_before": version_before,
        "version_after": version_before + 1,
        "summary": "Your confirmed profile change was saved.",
    }})
    return {"status": "confirmed", "memory_type": "long_term", "version": version_before + 1}


# ---------------------------------------------------------------- 8.5 ------
def _roots(text: str) -> list[str]:
    """Word roots, so that "Run" matches "Running" and "Cycle" matches "Cycling"."""
    roots = []
    for word in re.findall(r"[a-z]+", text):
        if word.endswith("ing") and len(word) > 5:
            word = word[:-3]
            if len(word) > 2 and word[-1] == word[-2]:
                word = word[:-1]
        roots.append(word[:-1] if word.endswith("e") and len(word) > 3 else word)
    return roots


def _same(a: str, b: str) -> bool:
    a, b = a.casefold().strip(), b.casefold().strip()
    if _roots(a) and _roots(a) == _roots(b):
        return True
    return a == b or (len(a) > 3 and len(b) > 3 and (a in b or b in a))


async def _active_memories(db: Any, user_id: str) -> list[dict[str, Any]]:
    now = datetime.utcnow()
    return [m async for m in db.memories.find({"user_id": user_id, "active": True})
            if m.get("expires_at") is None or m["expires_at"] > now]


async def _log_update(db: Any, context: dict[str, Any], signal_category: str, value: str, memory_type: str, action: str) -> None:
    await db.memory_updates.insert_one({
        "feedback_id": context["feedback_id"], "user_id": context["user_id"], "memory_type": memory_type,
        "memory_key": signal_category, "memory_value": value, "update_action": action, "created_at": context["now"],
    })


async def _apply_signal(db: Any, user: dict[str, Any], signal: FeedbackSignal, memories: list[dict[str, Any]],
                        profile_updates: dict[str, list[str]], context: dict[str, Any]) -> list[dict[str, Any]]:
    changes: list[dict[str, Any]] = []
    now = context["now"]

    def profile_list(field: str) -> list[str]:
        return profile_updates.setdefault(field, list(user.get(field) or []))

    if signal.negate:
        for memory in memories:
            if memory.get("memory_type") == "long_term" and _same(memory.get("content", ""), signal.value):
                await db.memories.update_one({"_id": memory["_id"]}, {"$set": {"active": False, "updated_at": now}})
                memory["active"] = False
                await _log_update(db, context, memory.get("category", signal.category), memory.get("content", ""), "long_term", "archived")
        for field in ("preferred_activities", "exercise_preferences", "dietary_preferences", "goals"):
            current = profile_list(field)
            remaining = [item for item in current if not _same(item, signal.value)]
            if len(remaining) != len(current):
                profile_updates[field] = remaining
        changes.append({"action": "archived", "description": f"Removed “{signal.value}” from your saved details."})
        return changes

    if signal.profile_field:
        current = profile_list(signal.profile_field)
        if not any(_same(item, signal.value) for item in current):
            current.append(signal.value)
        opposite_field = PROFILE_OPPOSITE.get(signal.profile_field)
        if opposite_field:
            profile_updates[opposite_field] = [item for item in profile_list(opposite_field) if not _same(item, signal.value)]

    opposite = OPPOSITE.get(signal.category)
    if opposite:
        for memory in memories:
            if memory.get("active") and memory.get("category", "").rstrip("s") == opposite.rstrip("s") and _same(memory.get("content", ""), signal.value):
                await db.memories.update_one({"_id": memory["_id"]}, {"$set": {"active": False, "updated_at": now}})
                memory["active"] = False
                await _log_update(db, context, memory["category"], memory.get("content", ""), memory.get("memory_type", "long_term"), "replaced")
                changes.append({"action": "replaced", "description": f"“{signal.value}” is no longer listed under {opposite.replace('_', ' ')}."})

    existing = next((m for m in memories if m.get("active") and m.get("memory_type") == signal.memory_type
                     and m.get("category", "").rstrip("s") == signal.category.rstrip("s")
                     and _same(m.get("content", ""), signal.value)), None)
    if existing:
        confidence = min(1.0, float(existing.get("confidence", 0.5)) + 0.1)
        importance = max(float(existing.get("importance", 0.5)), signal.importance)
        await db.memories.update_one({"_id": existing["_id"]}, {"$set": {"confidence": confidence, "importance": importance, "updated_at": now}})
        await _log_update(db, context, signal.category, signal.value, signal.memory_type, "reinforced")
        action = "reinforced"
    else:
        doc = {
            "user_id": context["user_id"], "category": signal.category, "content": signal.value,
            "memory_type": signal.memory_type, "source": "assistant_feedback", "confidence": signal.confidence,
            "importance": signal.importance, "active": True, "created_at": now, "updated_at": now,
            "expires_at": now + SESSION_TTL if signal.memory_type == "session" else None,
            "feedback_id": context["feedback_id"],
        }
        result = await db.memories.insert_one(doc)
        memories.append({**doc, "_id": result.inserted_id})
        await _log_update(db, context, signal.category, signal.value, signal.memory_type, "added")
        action = "added"
    changes.append({"action": action, "description": _describe(signal, action)})
    return changes


def _describe(signal: FeedbackSignal, action: str) -> str:
    verb = "Confirmed" if action == "reinforced" else "Saved"
    where = "for today" if signal.memory_type == "session" else "for future answers"
    labels = {
        "allergy": f"{verb} your allergy: {signal.value}",
        "diet": f"{verb} your diet: {signal.value}",
        "food_aversion": f"{verb} a food to avoid: {signal.value}",
        "activity_preference": f"{verb} {signal.value} as an activity you like",
        "activity_aversion": f"{verb} {signal.value} as something to avoid",
        "preference": f"{verb} a preference: {signal.value}",
        "dislike": f"{verb} something you dislike: {signal.value}",
        "goal": f"{verb} your goal: {signal.value}",
        "constraint": f"{verb} a routine constraint: {signal.value}",
        "communication": f"{verb} how you like answers: {signal.value}",
        "state": f"{verb} how things are: {signal.value}",
        "note": f"{verb} your note",
    }
    return f"{labels.get(signal.kind, verb)} ({where})."


# ---------------------------------------------------------------- 8.6 ------
async def _reinforce_used_context(db: Any, user_id: str, rated_message: Optional[dict[str, Any]], rating: str,
                                  had_signals: bool, context: dict[str, Any]) -> int:
    """Rating-based evolution of the memories that shaped the rated answer."""
    if not rated_message:
        return 0
    memory_ids = {item.get("memory_id") for item in rated_message.get("context_used", []) if item.get("memory_id")}
    adjusted = 0
    for memory_id in memory_ids:
        try:
            memory = await db.memories.find_one({"_id": ObjectId(memory_id), "user_id": user_id})
        except InvalidId:
            continue
        if not memory or not memory.get("active"):
            continue
        if rating == "helpful":
            await db.memories.update_one({"_id": memory["_id"]}, {"$set": {
                "confidence": round(min(1.0, float(memory.get("confidence", 0.5)) + 0.05), 3), "updated_at": context["now"]}})
            await _log_update(db, context, memory["category"], memory.get("content", ""), memory.get("memory_type", "long_term"), "reinforced_by_rating")
            adjusted += 1
        elif not had_signals and memory.get("category") not in SAFETY_CATEGORIES:
            # Unhelpful answer with no explanation: the context it relied on is
            # weighted down a little. Safety-relevant facts are never weakened.
            await db.memories.update_one({"_id": memory["_id"]}, {"$set": {
                "importance": round(max(0.2, float(memory.get("importance", 0.5)) - 0.05), 3), "updated_at": context["now"]}})
            await _log_update(db, context, memory["category"], memory.get("content", ""), memory.get("memory_type", "long_term"), "weakened_by_rating")
            adjusted += 1
    return adjusted


async def evolve_twin(db: Any, user_id: str, rating: str, correction: str, feedback_id: str,
                      rated_message: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Run the full ATEE loop for one piece of feedback."""
    try:
        user_object_id = ObjectId(user_id)
    except InvalidId as exc:
        raise HTTPException(status_code=401, detail="Invalid user token") from exc
    user = await db.users.find_one({"_id": user_object_id})
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    now = datetime.utcnow()
    context = {"user_id": user_id, "feedback_id": feedback_id, "now": now}
    signals = classify_and_score(analyse_feedback(correction), rating) if correction else []

    skipped: list[str] = []
    if str(user.get("health_consent") or "").casefold() == "no":
        skipped = [s.value for s in signals if s.category in HEALTH_CATEGORIES]
        signals = [s for s in signals if s.category not in HEALTH_CATEGORIES]
    if correction and not signals and not skipped:
        signals = [FeedbackSignal(kind="note", category="current_feedback", value=correction[:500], memory_type="session",
                                  importance=0.5, confidence=0.6, profile_field=None, clause=correction)]

    memories = await _active_memories(db, user_id)
    profile_updates: dict[str, list[str]] = {}
    applied: list[dict[str, Any]] = []
    pattern_proposal = None
    for signal in signals:
        for change in await _apply_signal(db, user, signal, memories, profile_updates, context):
            applied.append({**asdict(signal), **change, "activity": signal.value})
        if signal.memory_type == "session":
            # A temporary state seen on enough different days becomes a pattern proposal.
            proposal = await observe_states(db, user_id, signal.clause, "feedback" if rating != "neutral" else "chat", user)
            pattern_proposal = pattern_proposal or proposal

    if profile_updates:
        await db.users.update_one({"_id": user_object_id}, {"$set": {**profile_updates, "updated_at": now}})

    had_signals = any(signal.kind != "note" for signal in signals)
    adjusted = await _reinforce_used_context(db, user_id, rated_message, rating, had_signals, context)

    twin = await db.digital_twins.find_one({"user_id": user_id})
    version = (twin or {}).get("version", 1) + (1 if applied or adjusted else 0)
    if twin and (applied or adjusted):
        await db.digital_twins.update_one({"_id": twin["_id"]}, {"$set": {
            "profile": {**twin.get("profile", {}), **profile_updates}, "updated_at": now, "version": version}})

    descriptions = [change["description"] for change in applied]
    if skipped:
        descriptions.append(f"Not saved because sharing health details is turned off: {', '.join(skipped)}.")
    if adjusted:
        descriptions.append(f"{'Strengthened' if rating == 'helpful' else 'Lowered the weight of'} {adjusted} saved detail(s) used in this answer.")
    summary = " ".join(descriptions) or f"Assistant response marked {rating.replace('_', ' ')}."
    await db.twin_history.insert_one({"user_id": user_id, "event_type": "twin_evolved" if applied or adjusted else "response_feedback",
                                      "summary": summary, "feedback_id": feedback_id, "version": version, "created_at": now})
    memory_types = {change["memory_type"] for change in applied}
    return {
        "applied_changes": applied,
        "memory_type": "long_term" if "long_term" in memory_types else "session" if memory_types else None,
        "twin_version": version,
        "summary": summary,
        "reinforced_memories": adjusted,
        "pattern_proposal": pattern_proposal,
    }
