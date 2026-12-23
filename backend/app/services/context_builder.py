from datetime import datetime
from typing import Any, Dict, Iterable, Optional


TOPIC_TERMS = {
    "activity": ("exercise", "workout", "movement", "activity", "training", "run", "walk", "sport", "cycling", "fitness"),
    "sleep": ("sleep", "rest", "tired", "fatigue", "recovery"),
    "nutrition": ("food", "diet", "eat", "meal", "nutrition", "hydration", "water", "weight", "lose", "gain"),
    "stress": ("stress", "mood", "anxious", "overwhelmed", "mental", "feel"),
    "health": ("symptom", "pain", "health", "condition", "injury", "wellness"),
}


def _topics(text: str) -> set[str]:
    normalized = text.lower()
    return {topic for topic, terms in TOPIC_TERMS.items() if any(term in normalized for term in terms)}


def _value_text(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return ", ".join(str(item) for item in value if item)
    return str(value).strip() if value is not None else ""


def discover_context(
    query: str,
    user: Dict[str, Any],
    latest_log: Optional[Dict[str, Any]],
    long_term_memories: Iterable[Dict[str, Any]],
    session_memories: Iterable[Dict[str, Any]],
    recent_conversation: Iterable[Dict[str, Any]],
    semantic_memories: Iterable[Dict[str, Any]] = (),
) -> list[Dict[str, Any]]:
    candidates: list[Dict[str, Any]] = []
    query_topics = _topics(query)

    def add(label: str, value: Any, source: str, topic: Optional[str] = None, memory_type: str = "profile",
            confidence: float = 1.0, importance: float = 0.5, timestamp: Any = None,
            source_id: str = "", semantic_similarity: float = 0.0, active: bool = True,
            expires_at: Any = None) -> None:
        value_text = _value_text(value)
        if value_text:
            content_topics = _topics(f"{label} {value_text}")
            candidates.append({
                "label": label,
                "value": value_text,
                "source": source,
                "topic": topic,
                "topic_match": bool(content_topics.intersection(query_topics)),
                "memory_type": memory_type,
                "confidence": confidence,
                "importance": importance,
                "timestamp": timestamp,
                "source_id": source_id,
                "semantic_similarity": semantic_similarity,
                "active": active,
                "expires_at": expires_at,
            })

    profile_fields = (
        ("Full name", "full_name", "health"),
        ("Age", "age", "health"),
        ("Gender", "gender", "health"),
        ("Occupation", "occupation", "health"),
        ("Current goals", "goals", "goal"),
        ("Activity level", "activity_level", "activity"),
        ("Preferred activities", "preferred_activities", "activity"),
        ("Activities to avoid", "avoided_activities", "activity"),
        ("Exercise preferences", "exercise_preferences", "activity"),
        ("Dietary preferences", "dietary_preferences", "nutrition"),
        ("Diet type", "diet_type", "nutrition"),
        ("Typical sleep", "sleep_hours", "sleep"),
        ("Sleep quality", "sleep_quality", "sleep"),
        ("Lifestyle", "lifestyle_summary", "stress"),
        ("Health history", "health_history", "health"),
        ("Health conditions", "health_conditions", "health"),
        ("Allergies", "allergies", "health"),
        ("Medication details", "medications_details", "health"),
    )
    for label, field, topic in profile_fields:
        value = user.get(field)
        if field == "sleep_hours" and value is not None:
            value = f"{value} hours"
        add(label, value, "profile", topic)

    if latest_log:
        journal_fields = {
            "sleep_hours": ("Recent sleep", "sleep"),
            "steps": ("Recent activity", "activity"),
            "hydration_liters": ("Recent hydration", "nutrition"),
            "nutrition_score": ("Recent nutrition", "nutrition"),
            "stress_level": ("Recent stress", "stress"),
        }
        for field, (label, topic) in journal_fields.items():
            value = latest_log.get(field)
            if value is not None:
                suffix = " hours" if field == "sleep_hours" else " L" if field == "hydration_liters" else ""
                add(label, f"{value}{suffix}", "recent journal", topic, "journal",
                    0.9, 0.7, latest_log.get("updated_at") or latest_log.get("created_at"), str(latest_log.get("_id") or latest_log.get("id") or ""))

    for memory in long_term_memories:
        category = str(memory.get("category", "memory")).replace("_", " ").title()
        topics = _topics(f"{category} {memory.get('content', '')}")
        add(category, memory.get("content"), "long-term memory", next(iter(topics), None), "long_term",
            float(memory.get("confidence", 0.5)), float(memory.get("importance", 0.5)),
            memory.get("updated_at") or memory.get("created_at"), str(memory.get("id") or memory.get("_id") or ""),
            active=bool(memory.get("active", True)), expires_at=memory.get("expires_at"))

    for memory in session_memories:
        category = str(memory.get("category", "session")).replace("_", " ").title()
        topics = _topics(f"{category} {memory.get('content', '')}")
        add(f"Current {category.lower()}", memory.get("content"), "session memory", next(iter(topics), None), "session",
            float(memory.get("confidence", 0.5)), float(memory.get("importance", 0.5)),
            memory.get("updated_at") or memory.get("created_at"), str(memory.get("id") or memory.get("_id") or ""),
            active=bool(memory.get("active", True)), expires_at=memory.get("expires_at"))

    for message in recent_conversation:
        category = str(message.get("category", "conversation")).replace("_", " ").title()
        add(category, message.get("content"), "current conversation", None, "conversation",
            0.6, 0.4, message.get("created_at"), str(message.get("id") or ""))

    for memory in semantic_memories:
        category = str(memory.get("category", "memory")).replace("_", " ").title()
        topics = _topics(f"{category} {memory.get('content', '')}")
        add(category, memory.get("content"), "semantic memory",
            next(iter(topics), None), str(memory.get("memory_type") or "long_term"),
            float(memory.get("confidence", 0.5)), float(memory.get("importance", 0.5)),
            memory.get("updated_at") or memory.get("created_at"), str(memory.get("id") or memory.get("memory_id") or ""),
            float(memory.get("semantic_similarity", 0.0)), bool(memory.get("active", True)),
            memory.get("expires_at"))
    return candidates


def validate_context(candidates: Iterable[Dict[str, Any]], query: str) -> list[Dict[str, Any]]:
    query_topics = _topics(query)
    valid: list[Dict[str, Any]] = []
    for candidate in candidates:
        if not bool(candidate.get("active", True)):
            continue
        expires_at = candidate.get("expires_at")
        if expires_at:
            try:
                parsed_expiry = expires_at if isinstance(expires_at, datetime) else datetime.fromisoformat(str(expires_at).replace("Z", "+00:00"))
                if parsed_expiry.tzinfo is not None:
                    parsed_expiry = parsed_expiry.replace(tzinfo=None)
                if parsed_expiry <= datetime.utcnow():
                    continue
            except (TypeError, ValueError):
                continue
        text = f"{candidate['label']} {candidate['value']}".lower()
        candidate_topics = _topics(text)
        semantic_similarity = float(candidate.get("semantic_similarity", 0.0))
        declared_topic = candidate.get("topic")
        topic_match = bool(candidate.get("topic_match")) or bool(candidate_topics.intersection(query_topics)) or declared_topic in query_topics
        if query_topics and not topic_match and semantic_similarity < 0.6:
            continue
        if not candidate.get("value"):
            continue
        valid.append(candidate)
    return valid


def rank_context(candidates: Iterable[Dict[str, Any]], query: str) -> list[Dict[str, Any]]:
    query_topics = _topics(query)
    now = datetime.utcnow()
    ranked: list[Dict[str, Any]] = []
    for candidate in candidates:
        text = f"{candidate['label']} {candidate['value']}".lower()
        topic_match = bool(candidate.get("topic_match")) or bool(_topics(text).intersection(query_topics))
        semantic_similarity = float(candidate.get("semantic_similarity", 0.0))
        confidence = float(candidate.get("confidence", 0.5))
        importance = float(candidate.get("importance", 0.5))

        recency = 0.5
        timestamp = candidate.get("timestamp")
        if timestamp:
            try:
                parsed = timestamp if isinstance(timestamp, datetime) else datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
                if parsed.tzinfo is not None:
                    parsed = parsed.replace(tzinfo=None)
                age_hours = max(0.0, (now - parsed).total_seconds() / 3600.0)
                recency = max(0.0, 1.0 - min(age_hours / (30 * 24), 1.0))
            except (TypeError, ValueError):
                pass

        source_reliability = {
            "profile": 0.95,
            "long-term memory": 0.8,
            "session memory": 0.7,
            "recent journal": 0.8,
            "current conversation": 0.6,
            "semantic memory": 0.7,
        }.get(str(candidate.get("source")), 0.65)
        candidate = dict(candidate)
        # Normalized weights: topic 30%, semantic 20%, importance 15%, confidence 15%, freshness 10%, source 10%.
        candidate["relevance"] = round(
            0.30 * float(topic_match)
            + 0.20 * semantic_similarity
            + 0.15 * importance
            + 0.15 * confidence
            + 0.10 * recency
            + 0.10 * source_reliability,
            4,
        )
        ranked.append(candidate)
    return sorted(ranked, key=lambda item: item["relevance"], reverse=True)


def structure_context(candidates: Iterable[Dict[str, Any]]) -> list[Dict[str, Any]]:
    unique_context: list[Dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for candidate in candidates:
        key = (str(candidate["label"]), str(candidate["value"]))
        if key in seen:
            continue
        seen.add(key)
        item = {
            "label": str(candidate["label"]),
            "value": str(candidate["value"]),
            "source": str(candidate["source"]),
            "source_id": str(candidate.get("source_id") or ""),
            "memory_id": str(candidate.get("source_id") or ""),
            "memory_type": str(candidate.get("memory_type") or ""),
            "confidence": round(float(candidate.get("confidence", 0.5)), 2),
            "importance": round(float(candidate.get("importance", 0.5)), 2),
            "relevance": round(float(candidate.get("relevance", 0.0)), 2),
            "active": bool(candidate.get("active", True)),
        }
        if candidate.get("timestamp"):
            item["timestamp"] = str(candidate["timestamp"])
        if candidate.get("expires_at"):
            item["expires_at"] = str(candidate["expires_at"])
        unique_context.append(item)
        if len(unique_context) >= 12:
            break
    return unique_context


def build_relevant_context(
    query: str,
    user: Dict[str, Any],
    latest_log: Optional[Dict[str, Any]],
    long_term_memories: Iterable[Dict[str, Any]],
    session_memories: Iterable[Dict[str, Any]],
) -> list[Dict[str, str]]:
    candidates = discover_context(query, user, latest_log, long_term_memories, session_memories, (), ())
    validated = validate_context(candidates, query)
    ranked = rank_context(validated, query)
    return structure_context(ranked)