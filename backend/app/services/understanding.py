"""Open-ended understanding of what users say about themselves (ATEE, analysis stage).

RHealthTwin's slots, and this module's rule-based predecessor in atee.py, only
recognise statements that fit patterns written in advance. Here the language
model reads the message and reports, in its own words, anything that should
change future advice: "I'm fasting until sunset this month", "I share one
bathroom with six people", "I look after my father at night". Facts that fit no
known category are kept as free text together with what they affect, how long
they hold and whether suggestions must respect them.

For chat messages the updates arrive in the same model reply as the answer, so
learning needs no extra call. The model only proposes: every update is checked
here (it must quote the user's own words, be short and well-formed) and the
ATEE decides what is saved and what the user must confirm. The rules in atee.py
remain as a fallback for the offline demo mode or when the model is unavailable.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional

from app.services.atee import KINDS, FeedbackSignal, analyse_feedback
from app.services.concern_service import STATUSES
from app.services.semantic import detect_topics

MAX_UPDATES = 6
MAX_TEMPORARY_DAYS = 365
DEFAULT_TEMPORARY_DAYS = 30
FOR_NOW = re.compile(r"\b(?:these days|for now|at the moment|currently|temporarily|this month|for the time being)\b", re.I)

# What the model calls a type -> ATEE signal kind. Anything else is a free-text fact.
TYPE_TO_KIND = {
    "allergy": "allergy", "diet": "diet", "food_to_avoid": "food_aversion", "activity_liked": "activity_preference",
    "activity_to_avoid": "activity_aversion", "goal": "goal", "answer_style": "communication", "state": "state",
}
NAMED_KINDS = {"allergy", "diet", "food_aversion", "activity_preference", "activity_aversion"}  # their value is a name, e.g. "Cycling"
MAX_NAME_WORDS = 4
FACT_CATEGORY = {"health": "health_fact", "personal": "private_fact", "none": "personal_fact"}


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold().replace("’", "'").replace("'", ""))


def _said_by_user(quote: str, message: str) -> bool:
    """The quoted evidence must come from the user's message (guards against invented facts)."""
    quoted, said = _words(quote), _words(message)
    if not quoted:
        return False
    if " ".join(quoted) in " ".join(said):
        return True
    return sum(word in set(said) for word in quoted) / len(quoted) >= 0.8


def _text(value: Any, limit: int) -> str:
    text = " ".join(str(value).split()) if isinstance(value, (str, int, float)) else ""
    return "".join(ch for ch in text if ch.isprintable())[:limit].strip(" .")


def _duration(value: Any) -> tuple[str, Optional[int]]:
    """-> (memory type, days until it expires or None)."""
    text = str(value).strip().casefold()
    if text in {"today", "now", "1", "1.0", "0"}:
        return "session", None
    match = re.match(r"\d+", text)
    if match:
        return "long_term", min(MAX_TEMPORARY_DAYS, max(1, int(match.group())))
    return "long_term", None


def parse_updates(raw: Any, message: str, following: Iterable[str] = ()) -> Optional[list[FeedbackSignal]]:
    """Validated twin updates, or None when the model gave no usable list (use the fallback rules).

    ``following`` names the problems already followed from day to day.
    """
    following = {name.casefold() for name in following}
    if not isinstance(raw, list):
        return None
    signals: list[FeedbackSignal] = []
    for item in raw[:MAX_UPDATES]:
        if not isinstance(item, dict):
            continue
        fact, quote = _text(item.get("fact"), 200), _text(item.get("quote"), 400)
        if not fact or not _said_by_user(quote, message):
            continue
        sensitive = str(item.get("sensitive") or "none").casefold()
        sensitive = sensitive if sensitive in FACT_CATEGORY else "none"
        kind = TYPE_TO_KIND.get(str(item.get("type") or "").casefold(), "fact")
        explained = kind in NAMED_KINDS and len(_words(fact)) > MAX_NAME_WORDS
        if explained and kind != "allergy":
            kind = "fact"  # a described situation is not a category name; keep its full meaning and sensitivity
        negate = str(item.get("action") or "add").casefold() == "remove"
        memory_type, days = _duration(item.get("lasts", "lasting"))
        if memory_type == "long_term" and not days and kind == "fact" and FOR_NOW.search(quote):
            days = DEFAULT_TEMPORARY_DAYS  # said to be temporary, so it must not stay forever
        if kind in {"allergy", "communication"} or negate:
            memory_type, days = "long_term", None
        concern = _text(item.get("concern"), 80).lower() or None if str(item.get("type")).casefold() == "state" else None
        status = str(item.get("status") or "new").casefold()
        status = status if status in STATUSES else "new"
        if concern and status in {"new", "still"} and concern.casefold() not in following and str(item.get("lasts")).strip().casefold() == "lasting":
            concern = None  # permanent, so it is a lasting fact and not a problem to follow until it is gone
        if concern:
            kind, memory_type, days, negate = "state", "session", None, False  # followed day by day by concern_service
        if kind == "state" and memory_type == "long_term":
            kind = "fact"  # a condition that lasts longer than today is a fact about the user
        if kind == "fact":
            if sensitive == "none" and "symptom" in detect_topics(fact):
                sensitive = "health"  # never treat a health detail as ordinary because the model did not flag it
            category, importance, profile_field = FACT_CATEGORY[sensitive], 0.7, None
        else:
            category, _, importance, profile_field = KINDS[kind]
        if kind == "goal" and memory_type == "session":
            continue  # "a goal for today" is the question itself
        limits = item.get("limits") is True or explained or kind in {"allergy", "food_aversion", "activity_aversion"}
        if memory_type == "session" or days:
            profile_field = None  # the profile holds lasting facts only
        signals.append(FeedbackSignal(
            kind=kind, category=category, value=fact[:1].upper() + fact[1:], memory_type=memory_type,
            importance=max(importance, 0.9) if limits else importance, confidence=0.85, profile_field=profile_field,
            clause=quote, negate=negate, relevant_when=_text(item.get("relevant_when"), 200),
            limits=limits, expires_days=days, replaces=_text(item.get("replaces"), 200) or None, understood=True,
            concern=concern, status=status, health=sensitive == "health" or bool(concern)))
    return _with_allergy_check(signals, message)


def _with_allergy_check(signals: list[FeedbackSignal], message: str) -> list[FeedbackSignal]:
    """Safety net: an allergy the rules can see is never lost because the model skipped it."""
    covered = " ".join(signal.value.casefold() for signal in signals if signal.kind == "allergy")
    if message.rstrip().endswith("?") and " allergic to" not in message.casefold():
        return signals
    for signal in analyse_feedback(message):
        negated = re.search(r"\b(?:not|no longer|never|isn'?t|aren'?t)\s+allergic\b|\bif\b.*\ballergic\b|\bam i allergic\b", signal.clause, re.I)
        if signal.kind == "allergy" and not negated and not any(word in covered for word in _words(signal.value) if len(word) > 3) \
                and re.search(r"\bi(?:'?m| am)\s+(?:\w+\s+)?allergic", signal.clause.replace("’", "'"), re.I):
            signals.append(signal)
    return signals
