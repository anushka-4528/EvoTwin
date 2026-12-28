"""Adaptive Context Construction Module (ACCM).

RHealthTwin's Responsible Prompt Engine extracts the context slot (CP) from the
current user input with a predefined template, which its authors name as an open
challenge: it "limits flexibility in highly variable or ambiguous contexts".
EvoHealthTwin builds CP from the user's Hierarchical Digital Twin instead, and
decides what matters by meaning, without topic lists or templates:

1. Context discovery  - gather every item from Long-Term Memory (profile + saved
   memories), Session Memory and the recent journal, whatever kind of fact it is.
2. Context validation - drop empty, expired, stale, low-confidence,
   consent-restricted, duplicate and contradicted items.
3. Context ranking    - order the items by semantic similarity to the query,
   importance, confidence and recency, and shortlist them. Only a very large
   twin is cut here, and never its safety items, limits or goals. The language
   model then judges what each shortlisted item means for this request and
   selects the ones that matter, before it writes the answer and in the same
   call (rpe.SELECTION_RULES, ``ContextProfile.apply_selection``). Embedding
   similarity alone cannot do this: "How can I unwind?" shares nothing with
   "Plays the harmonica".
4. Context structuring - organise the items hierarchically (medical,
   preferences, lifestyle, ...) into the Context Profile, the RPE's CP slot.

Every exclusion is recorded with a reason, so the selection is explainable.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable, Optional

from app.services.semantic import lexical_similarity, stable_id

SECTION_TITLES = {
    "medical": "Medical context",
    "preferences": "User preferences",
    "lifestyle": "Lifestyle context",
    "personal": "Personal context",
    "recent_state": "Recent state",
    "session": "Session context",
    "interaction": "Interaction preferences",
}
SECTION_ORDER = list(SECTION_TITLES)
FACT_KEYS = {"personal_fact", "private_fact", "health_fact"}  # free-text facts understood by the ATEE

PLACEHOLDER_VALUES = {"", "none", "n/a", "na", "null", "prefer not to say", "no", "unknown"}

# Ranking weights and thresholds (documented so they can be reported/ablated).
WEIGHTS = {"relevance": 0.55, "importance": 0.20, "confidence": 0.15, "recency": 0.10}
SHORTLIST = 60  # most items shown to the model; ordinary twins are smaller, so nothing is cut
# Calibration of raw MiniLM cosine similarity (unrelated pairs ~0.0-0.2, strong
# matches ~0.45-0.7) onto the relevance scale: (sim - FLOOR) / SPAN, clipped.
SEMANTIC_FLOOR = 0.10
SEMANTIC_SPAN = 0.45
MIN_CONFIDENCE = 0.30
JOURNAL_MAX_AGE_DAYS = 7
HALF_LIFE_DAYS = {"long_term": 120.0, "session": 1.0, "journal": 3.0}

# Never cut from the shortlist, besides safety-critical items and limits.
ALWAYS_KEYS = {"goal", "avoided_activities", "food_aversion", "dietary_preferences"}

# Pairs of keys that contradict each other at the value level.
OPPOSING_KEYS = [("preferred_activities", "avoided_activities")]


@dataclass
class ContextItem:
    label: str
    value: str
    key: str
    section: str
    layer: str  # long_term | session
    source: str  # profile | long-term memory | session memory | recent journal | current conversation
    importance: float = 0.5
    confidence: float = 0.8
    updated_at: Optional[datetime] = None
    memory_id: Optional[str] = None
    safety_critical: bool = False
    values: list[str] = field(default_factory=list)
    learned: bool = False  # understood from free text by the ATEE
    limits: bool = False  # suggestions must respect it
    relevant_when: str = ""  # when the fact matters, described by the model as it was learned
    said: str = ""  # the user's own words, kept so that a summary cannot lose their meaning
    consent_scope: Optional[str] = None  # health | measurements | women_health
    relevance: float = 0.0
    recency: float = 1.0
    score: float = 0.0
    reason: str = ""

    @property
    def item_id(self) -> str:
        return stable_id(self.source, self.key, self.label, self.value)

    @property
    def text(self) -> str:
        return f"{self.label}: {self.value}"

    @property
    def always(self) -> bool:
        return self.safety_critical or self.limits or self.key in ALWAYS_KEYS

    @property
    def explained(self) -> str:
        """The value as the prompt shows it."""
        return f'{self.value} (in their words: "{self.said}")' if self.learned and self.said and self.key in FACT_KEYS else self.value

    def set_values(self, values: list[str]) -> None:
        self.values = values
        self.value = ", ".join(values)

    def as_context(self) -> dict[str, Any]:
        record = {
            "label": self.label,
            "value": self.value,
            "source": self.source,
            "section": SECTION_TITLES[self.section],
            "layer": self.layer,
            "key": self.key,
            "score": round(self.score, 3),
            "relevance": round(self.relevance, 3),
            "reason": self.reason,
        }
        if self.memory_id:
            record["memory_id"] = self.memory_id
        return record


@dataclass
class ContextProfile:
    """Structured output of the ACCM, consumed by the RPE as the CP slot."""

    query: str
    selected: list[ContextItem]
    interaction: list[ContextItem]
    excluded: list[dict[str, Any]]
    conflicts: list[dict[str, Any]]
    stats: dict[str, Any]
    scorer: str

    def sections(self) -> dict[str, list[ContextItem]]:
        grouped: dict[str, list[ContextItem]] = {}
        for section in SECTION_ORDER:
            items = [item for item in [*self.selected, *self.interaction] if item.section == section]
            if items:
                grouped[SECTION_TITLES[section]] = items
        return grouped

    def items_with_key(self, *keys: str) -> list[ContextItem]:
        return [item for item in [*self.selected, *self.interaction] if item.key in keys]

    def values_for(self, *keys: str) -> list[str]:
        values: list[str] = []
        for item in self.items_with_key(*keys):
            for value in item.values or [item.value]:
                if value.casefold() not in {existing.casefold() for existing in values}:
                    values.append(value)
        return values

    def context_used(self) -> list[dict[str, Any]]:
        return [item.as_context() for item in [*self.selected, *self.interaction]]

    def to_prompt_dict(self) -> dict[str, list[dict[str, Any]]]:
        numbers = {item.item_id: number for number, item in self.numbered().items()}
        return {
            title: [{"label": item.label, "value": item.explained, **({"id": numbers[item.item_id]} if item.item_id in numbers else {})}
                    for item in items]
            for title, items in self.sections().items()
        }

    def numbered(self) -> dict[int, ContextItem]:
        """The items the model chooses from, numbered in the order the prompt shows them."""
        return dict(enumerate((item for items in self.sections().values() for item in items if item.section != "interaction"), start=1))

    def apply_selection(self, selection: Any) -> None:
        """Keep what the model judged relevant to this question, with its reasons (final step of ranking).

        ``selection`` is the model's list of {"item": number, "why": text}. Without a usable
        list the whole shortlist stays recorded as used.
        """
        if not isinstance(selection, list):
            return
        reasons: dict[int, str] = {}
        for entry in selection:
            number, why = (entry.get("item"), entry.get("why")) if isinstance(entry, dict) else (entry, "")
            digits = re.search(r"\d+", str(number))
            if digits:
                reasons.setdefault(int(digits.group()), _clean(why)[:200])
        numbered = self.numbered()
        if selection and not reasons.keys() & numbered.keys():
            return
        self.selected = []
        for number, item in numbered.items():
            if number in reasons:
                item.relevance, item.reason = 1.0, reasons[number] or "matters for this question"
                self.selected.append(item)
            else:
                self.excluded.append({"label": item.label, "value": item.value, "source": item.source, "reason":
                                      "kept as a safety rule, but not needed for this answer" if item.safety_critical or item.limits
                                      else "does not matter for this question"})
        self.stats["selected"] = len(self.selected) + len(self.interaction)
        self.scorer = "model"

    def summary(self) -> dict[str, Any]:
        return {
            "sections": {title: [item.as_context() for item in items] for title, items in self.sections().items()},
            "excluded": self.excluded,
            "conflicts": self.conflicts,
            "stats": self.stats,
            "scorer": self.scorer,
        }


# --------------------------------------------------------------------------
# Stage 1: discovery
# --------------------------------------------------------------------------

# field, label, key, section, importance, safety_critical, consent scope
PROFILE_FIELDS: list[tuple[str, str, str, str, float, bool, Optional[str]]] = [
    ("goals", "Current goals", "goal", "preferences", 0.85, False, None),
    ("activity_level", "Activity level", "activity_level", "lifestyle", 0.6, False, None),
    ("preferred_activities", "Preferred activities", "preferred_activities", "preferences", 0.8, False, None),
    ("avoided_activities", "Activities to avoid", "avoided_activities", "preferences", 0.85, False, None),
    ("exercise_preferences", "Exercise preferences", "exercise_preferences", "preferences", 0.7, False, None),
    ("dietary_preferences", "Dietary preferences", "dietary_preferences", "preferences", 0.75, False, None),
    ("diet_type", "Diet type", "dietary_preferences", "preferences", 0.75, False, None),
    ("sleep_quality", "Sleep quality", "sleep", "lifestyle", 0.6, False, None),
    ("lifestyle_summary", "Lifestyle", "lifestyle", "lifestyle", 0.6, False, None),
    ("occupation", "Occupation", "occupation", "personal", 0.5, False, None),
    ("age", "Age", "age", "personal", 0.5, False, None),
    ("health_history", "Health history", "health_history", "medical", 0.85, True, "health"),
    ("health_conditions", "Health conditions", "health_condition", "medical", 0.95, True, "health"),
    ("allergies", "Allergies", "allergy", "medical", 1.0, True, "health"),
    ("medications_details", "Medications", "medication", "medical", 0.9, True, "health"),
    ("heart_rate", "Resting heart rate", "health_measurement", "medical", 0.6, False, "measurements"),
    ("blood_glucose", "Blood glucose", "health_measurement", "medical", 0.6, False, "measurements"),
    ("women_health_conditions", "Women's health", "women_health", "medical", 0.8, True, "women_health"),
    ("menstrual_cycle", "Menstrual cycle", "women_health", "medical", 0.6, False, "women_health"),
]

# memory category -> (key, section, label, importance floor, safety_critical, consent scope)
MEMORY_CATEGORIES: dict[str, tuple[str, str, str, float, bool, Optional[str]]] = {
    "goal": ("goal", "preferences", "Goal", 0.8, False, None),
    "preferred_activity": ("preferred_activities", "preferences", "Preferred activities", 0.75, False, None),
    "preferred_activities": ("preferred_activities", "preferences", "Preferred activities", 0.75, False, None),
    "avoided_activity": ("avoided_activities", "preferences", "Activities to avoid", 0.8, False, None),
    "avoided_activities": ("avoided_activities", "preferences", "Activities to avoid", 0.8, False, None),
    "exercise_preference": ("exercise_preferences", "preferences", "Exercise preferences", 0.7, False, None),
    "dietary_preference": ("dietary_preferences", "preferences", "Dietary preferences", 0.75, False, None),
    "food_aversion": ("food_aversion", "preferences", "Foods to avoid", 0.8, False, None),
    "preference": ("preference", "preferences", "Preference", 0.6, False, None),
    "dislike": ("dislike", "preferences", "Dislike", 0.6, False, None),
    "activity_level": ("activity_level", "lifestyle", "Activity level", 0.6, False, None),
    "sleep_preference": ("sleep", "lifestyle", "Sleep", 0.6, False, None),
    "lifestyle": ("lifestyle", "lifestyle", "Lifestyle", 0.6, False, None),
    "constraint": ("constraint", "lifestyle", "Routine constraint", 0.7, False, None),
    "personal_information": ("personal", "personal", "Personal information", 0.4, False, None),
    "health_condition": ("health_condition", "medical", "Health conditions", 0.95, True, "health"),
    "allergy": ("allergy", "medical", "Allergies", 1.0, True, "health"),
    "medication": ("medication", "medical", "Medications", 0.9, True, "health"),
    "health_measurement": ("health_measurement", "medical", "Health measurement", 0.6, False, "measurements"),
    "women_health": ("women_health", "medical", "Women's health", 0.7, False, "women_health"),
    "health_history": ("health_history", "medical", "Health history", 0.85, True, "health"),
    "medical_report_excerpt": ("medical_report_excerpt", "medical", "From your health report", 0.8, True, "health"),
    "health_pattern": ("health_pattern", "medical", "Recurring pattern", 0.85, True, "health"),
    # Free-text facts the ATEE understood.
    "personal_fact": ("personal_fact", "personal", "About you", 0.6, False, None),
    "private_fact": ("private_fact", "personal", "About you", 0.6, False, None),
    "health_fact": ("health_fact", "medical", "Health detail", 0.8, True, "health"),
    "communication_preference": ("communication_preference", "interaction", "How you like answers", 0.7, False, None),
    "mood": ("mood", "session", "How you feel", 0.6, False, None),
    "symptom": ("symptom", "session", "Health concern", 0.8, True, None),
    "current_feedback": ("current_feedback", "session", "Your note", 0.5, False, None),
    "state": ("state", "session", "Current situation", 0.6, False, None),
}

LIST_KEYS = {"goal", "preferred_activities", "avoided_activities", "exercise_preferences", "dietary_preferences",
             "health_condition", "allergy", "women_health", "food_aversion"}


def _clean(value: Any) -> str:
    text = str(value).strip() if value is not None else ""
    text = "".join(ch for ch in text if ch.isprintable())
    return text[:300]


def _as_values(value: Any) -> list[str]:
    raw = value if isinstance(value, (list, tuple)) else [value]
    return [_clean(item) for item in raw if _clean(item).casefold() not in PLACEHOLDER_VALUES]


def _discover_profile(user: dict[str, Any]) -> list[ContextItem]:
    items: list[ContextItem] = []
    updated_at = user.get("updated_at")
    for field_name, label, key, section, importance, safety, consent in PROFILE_FIELDS:
        values = _as_values(user.get(field_name))
        if not values:
            continue
        item = ContextItem(label=label, value="", key=key, section=section, layer="long_term", source="profile",
                           importance=importance, confidence=1.0, updated_at=updated_at,
                           safety_critical=safety, consent_scope=consent)
        item.set_values(values)
        items.append(item)
    if user.get("sleep_hours") is not None:
        items.append(ContextItem(label="Typical sleep", value=f"{user['sleep_hours']} hours", key="sleep",
                                 section="lifestyle", layer="long_term", source="profile",
                                 importance=0.65, confidence=1.0, updated_at=updated_at))
    systolic, diastolic = user.get("blood_pressure_systolic"), user.get("blood_pressure_diastolic")
    if systolic is not None:
        reading = f"{systolic}/{diastolic} mmHg" if diastolic is not None else f"{systolic} mmHg systolic"
        items.append(ContextItem(label="Blood pressure", value=reading, key="health_measurement", section="medical",
                                 layer="long_term", source="profile",
                                 importance=0.65, confidence=1.0, updated_at=updated_at, consent_scope="measurements"))
    return items


def _discover_memories(memories: Iterable[dict[str, Any]], layer: str) -> list[ContextItem]:
    items: list[ContextItem] = []
    for memory in memories:
        category = str(memory.get("category", "memory"))
        content = _clean(memory.get("content"))
        # Onboarding memories mirror the structured profile, which is the
        # canonical long-term record, so they are not discovered twice.
        if category.startswith("conversation_") or memory.get("source") == "onboarding":
            continue
        default_section = "session" if layer == "session" else "lifestyle"
        key, section, label, importance_floor, safety, consent = MEMORY_CATEGORIES.get(
            category, (category, default_section, category.replace("_", " ").capitalize(), 0.5, False, None)
        )
        if layer == "session" and section not in {"session", "interaction", "medical"}:
            label = f"Today: {label.lower()}"
            section = "session"
        item = ContextItem(
            label=label, value=content, key=key, section=section, layer=layer,
            source="session memory" if layer == "session" else "long-term memory",
            learned=bool(memory.get("understood")), limits=bool(memory.get("limits")),
            said=_clean(memory.get("said")), relevant_when=_clean(memory.get("relevant_when")),
            importance=max(float(memory.get("importance", 0.5)), importance_floor if memory.get("source") != "assistant_feedback" else 0.0),
            confidence=float(memory.get("confidence", 0.5)),
            updated_at=memory.get("updated_at") or memory.get("created_at"),
            memory_id=str(memory.get("id") or memory.get("_id") or "") or None,
            safety_critical=safety, consent_scope=consent,
        )
        item.values = [content] if content else []
        items.append(item)
    return items


def _discover_journal(latest_log: Optional[dict[str, Any]]) -> list[ContextItem]:
    if not latest_log:
        return []
    timestamp = latest_log.get("updated_at") or latest_log.get("created_at")
    fields = [
        ("sleep_hours", "Recent sleep", "{} hours"),
        ("steps", "Recent activity", "{} steps"),
        ("hydration_liters", "Recent hydration", "{} L"),
        ("nutrition_score", "Recent nutrition score", "{}/100"),
        ("stress_level", "Recent stress level", "{}/100"),
        ("notes", "Recent journal note", "{}"),
    ]
    items = []
    for field_name, label, template in fields:
        value = latest_log.get(field_name)
        if value is None or _clean(value) == "":
            continue
        text = template.format(_clean(value))
        items.append(ContextItem(label=label, value=text, key=f"journal_{field_name}", section="recent_state",
                                 layer="session", source="recent journal",
                                 importance=0.6, confidence=0.9, updated_at=timestamp))
    return items


# --------------------------------------------------------------------------
# Stage 2: validation
# --------------------------------------------------------------------------

def _consent_allows(user: dict[str, Any], scope: Optional[str]) -> bool:
    if scope is None:
        return True
    consent_field = {"health": "health_consent", "measurements": "health_measurements_consent",
                     "women_health": "women_health_consent"}[scope]
    consent = user.get(consent_field)
    return consent is None or str(consent).strip().casefold() == "yes"


def _age_days(timestamp: Optional[datetime], now: datetime) -> Optional[float]:
    if not isinstance(timestamp, datetime):
        return None
    return max(0.0, (now - timestamp).total_seconds() / 86400.0)


def _normalise(value: str) -> str:
    # "Typical sleep: 7.5 hours" and "7.5 hours" describe the same fact.
    value = value.split(":", 1)[-1]
    return " ".join(value.casefold().replace("-", " ").split())


def _validate(user: dict[str, Any], items: list[ContextItem], now: datetime):
    excluded: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    valid: list[ContextItem] = []

    def drop(item: ContextItem, reason: str) -> None:
        excluded.append({"label": item.label, "value": item.value, "source": item.source, "reason": reason})

    for item in items:
        if not item.value or _normalise(item.value) in PLACEHOLDER_VALUES:
            drop(item, "empty value")
        elif not _consent_allows(user, item.consent_scope):
            drop(item, "consent not given for this information")
        elif item.confidence < MIN_CONFIDENCE:
            drop(item, f"low confidence ({item.confidence:.2f})")
        elif item.source == "recent journal" and (_age_days(item.updated_at, now) or 0) > JOURNAL_MAX_AGE_DAYS:
            drop(item, f"journal entry older than {JOURNAL_MAX_AGE_DAYS} days")
        else:
            valid.append(item)

    # Duplicates: memory values already represented by a profile field (or by
    # another memory) are merged into the stronger item.
    deduped: list[ContextItem] = []
    seen_values: dict[tuple[str, str], ContextItem] = {}
    for item in sorted(valid, key=lambda entry: (entry.source != "profile", -entry.importance)):
        values = item.values or [item.value]
        keys = [(item.key, _normalise(value)) for value in values]
        if item.key not in LIST_KEYS:
            keys = [(item.key, _normalise(item.value))]
        if all(key in seen_values for key in keys):
            kept = seen_values[keys[0]]
            kept.importance = max(kept.importance, item.importance)
            kept.memory_id = kept.memory_id or item.memory_id
            if item.updated_at and (kept.updated_at is None or item.updated_at > kept.updated_at):
                kept.updated_at = item.updated_at
            drop(item, f"duplicate of {kept.label.lower()} ({kept.source})")
            continue
        for key in keys:
            seen_values.setdefault(key, item)
        deduped.append(item)

    # Conflicts: the same value cannot be both preferred and avoided. The most
    # recent statement wins; on a tie the safer "avoid" statement wins.
    for positive_key, negative_key in OPPOSING_KEYS:
        positives = [item for item in deduped if item.key == positive_key]
        negatives = [item for item in deduped if item.key == negative_key]
        for positive in positives:
            for negative in negatives:
                shared = {_normalise(v) for v in positive.values} & {_normalise(v) for v in negative.values}
                for value in shared:
                    pos_time = positive.updated_at or datetime.min
                    neg_time = negative.updated_at or datetime.min
                    winner, loser = (positive, negative) if pos_time > neg_time else (negative, positive)
                    loser.set_values([v for v in loser.values if _normalise(v) != value])
                    conflicts.append({"value": value, "kept": winner.label, "discarded": loser.label,
                                      "reason": "newer statement wins" if pos_time != neg_time else "safer statement wins on tie"})
    final = []
    for item in deduped:
        if item.key in {key for pair in OPPOSING_KEYS for key in pair} and not item.values:
            drop(item, "superseded by a newer, contradicting preference")
        else:
            final.append(item)
    return final, excluded, conflicts


# --------------------------------------------------------------------------
# Stage 3: ranking
# --------------------------------------------------------------------------

def _recency(item: ContextItem, now: datetime) -> float:
    if item.source == "profile":
        return 1.0
    age = _age_days(item.updated_at, now)
    if age is None:
        return 0.7
    half_life = HALF_LIFE_DAYS["journal"] if item.source == "recent journal" else HALF_LIFE_DAYS[item.layer]
    return math.exp(-math.log(2) * age / half_life)


def _rank(items: list[ContextItem], query: str, now: datetime, semantic_scores: Optional[dict[str, float]]) -> list[ContextItem]:
    """Local ordering by meaning, importance, confidence and recency (used to shortlist, not to judge)."""
    for item in items:
        similarity = (semantic_scores or {}).get(item.item_id)
        if similarity is not None:
            item.relevance = max(0.0, min(1.0, (similarity - SEMANTIC_FLOOR) / SEMANTIC_SPAN))
            item.reason = "close in meaning to your question"
        else:
            item.relevance = min(1.0, lexical_similarity(query, f"{item.text} {item.relevant_when}") * 1.5)
            item.reason = "saved detail"
        item.recency = _recency(item, now)
        item.score = (WEIGHTS["relevance"] * item.relevance + WEIGHTS["importance"] * item.importance
                      + WEIGHTS["confidence"] * item.confidence + WEIGHTS["recency"] * item.recency)
    return sorted(items, key=lambda item: item.score, reverse=True)


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------

def _map_semantic_hits(candidates: list[ContextItem], hits: Iterable[dict[str, Any]]) -> dict[str, float]:
    """Attach ChromaDB similarities (FR7) to twin items.

    Hits come from the vector index of the user's memories. A hit maps to the
    item with the same memory id; profile items, whose onboarding copies are
    what the index holds, are matched by value.
    """
    by_id: dict[str, float] = {}
    by_value: dict[str, float] = {}
    for hit in hits:
        similarity = float(hit.get("semantic_similarity", 0.0))
        memory_id = str(hit.get("memory_id") or hit.get("id") or "")
        if memory_id:
            by_id[memory_id] = max(similarity, by_id.get(memory_id, 0.0))
        value = _normalise(str(hit.get("content", "")))
        if value:
            by_value[value] = max(similarity, by_value.get(value, 0.0))
    scores: dict[str, float] = {}
    for item in candidates:
        matches = [by_id[item.memory_id]] if item.memory_id and item.memory_id in by_id else []
        matches += [by_value[_normalise(v)] for v in (item.values or [item.value]) if _normalise(v) in by_value]
        if matches:
            scores[item.item_id] = max(matches)
    return scores


def construct_context(
    query: str,
    user: dict[str, Any],
    latest_log: Optional[dict[str, Any]] = None,
    long_term_memories: Iterable[dict[str, Any]] = (),
    session_memories: Iterable[dict[str, Any]] = (),
    conversation: Iterable[dict[str, Any]] = (),
    *,
    semantic_hits: Optional[Iterable[dict[str, Any]]] = None,
    user_id: str = "",
    shortlist: int = SHORTLIST,
    now: Optional[datetime] = None,
) -> ContextProfile:
    now = now or datetime.utcnow()
    discovered = [
        *_discover_profile(user),
        *_discover_memories(long_term_memories, "long_term"),
        *_discover_memories(session_memories, "session"),
        *_discover_journal(latest_log),
    ]
    validated, excluded, conflicts = _validate(user, discovered, now)

    interaction = [item for item in validated if item.section == "interaction"]
    candidates = [item for item in validated if item.section != "interaction"]
    semantic_scores = _map_semantic_hits(candidates, semantic_hits) if semantic_hits is not None else None
    # A short follow-up ("what about tomorrow?") is ranked together with the turn it continues. The
    # turns themselves reach the model as chat history, so they are not repeated as saved context.
    previous = next((str(turn.get("content", "")) for turn in reversed(list(conversation)) if turn.get("role") == "user"), "")
    ranked = _rank(candidates, f"{query} {previous}", now, semantic_scores)

    always = [item for item in ranked if item.always]
    others = [item for item in ranked if not item.always]
    room = max(0, shortlist - len(always))
    selected = [*always, *others[:room]]
    excluded += [{"label": item.label, "value": item.value, "source": item.source,
                  "reason": f"far from this question in meaning (outside the top {shortlist} items)"} for item in others[room:]]
    for item in interaction:
        item.relevance, item.reason, item.score = 1.0, "how you asked EvoTwin to answer", 1.0

    return ContextProfile(
        query=query,
        selected=selected,
        interaction=interaction,
        excluded=excluded,
        conflicts=conflicts,
        stats={"discovered": len(discovered), "validated": len(validated), "shortlisted": len(selected),
               "selected": len(selected) + len(interaction)},
        scorer="chroma" if semantic_scores is not None else "lexical",
    )
