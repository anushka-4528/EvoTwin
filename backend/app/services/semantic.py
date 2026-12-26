"""Relevance scoring used by the Adaptive Context Construction Module (ACCM).

The lexical/topic scorer here is always available and deterministic. When
SEMANTIC_BACKEND=chroma, the ACCM also receives embedding similarities from the
ChromaDB memory index (app.services.vector_service) and uses whichever signal
is stronger for each item.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from typing import Iterable, Optional

logger = logging.getLogger(__name__)

# Token prefixes per topic. A token matches a topic when it starts with one of
# the prefixes (so "run" matches "running" and "runner").
TOPIC_TERMS: dict[str, tuple[str, ...]] = {
    "activity": (
        "exercis", "workout", "movement", "activ", "train", "run", "jog", "walk", "sport", "cycl", "bike",
        "fitness", "gym", "yoga", "swim", "stretch", "step", "strength", "cardio", "hik", "danc", "pilates",
    ),
    "sleep": ("sleep", "rest", "tired", "fatigu", "recover", "insomni", "nap", "bedtime", "wake", "exhaust"),
    "nutrition": (
        "food", "diet", "eat", "meal", "nutri", "breakfast", "lunch", "dinner", "snack", "protein", "vegetarian",
        "vegan", "calori", "carb", "sugar", "fruit", "vegetabl", "cook", "recipe", "allerg",
        "restaurant", "grocer", "hungry", "hunger", "picnic", "bake", "baking",
    ),
    "hydration": ("water", "hydrat", "drink", "thirst", "fluid"),
    "stress": (
        "stress", "mood", "anxi", "overwhelm", "mental", "worri", "depress", "calm", "relax", "burnout", "sad",
        "lonel", "motivat", "focus", "pressure", "panic",
    ),
    "symptom": (
        "symptom", "pain", "ache", "dizz", "fever", "cough", "headach", "nausea", "injur", "sick", "hurt",
        "breath", "chest", "faint", "rash", "sore", "vomit", "bleed", "swell", "cramp", "condition", "asthma",
        "diabet", "pressure", "medic",
    ),
    "weight": ("weight", "bmi", "slim", "obes"),
}

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "of", "to", "in", "on", "for", "with", "at", "by", "from", "is", "am",
    "are", "was", "were", "be", "been", "it", "its", "i", "me", "my", "we", "you", "your", "should", "could", "would",
    "can", "do", "does", "did", "what", "how", "which", "that", "this", "these", "those", "some", "any", "today",
    "about", "so", "too", "very", "just", "get", "have", "has", "had", "will", "want", "need", "help", "please",
}


def tokenize(text: str) -> list[str]:
    return [token for token in re.findall(r"[a-z]+", text.lower()) if token not in STOPWORDS and len(token) > 1]


def stem(token: str) -> str:
    for suffix in ("ingly", "ing", "edly", "ed", "ies", "es", "s", "ly"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def detect_topics(text: str) -> set[str]:
    tokens = tokenize(text)
    return {
        topic
        for topic, prefixes in TOPIC_TERMS.items()
        if any(token.startswith(prefix) for token in tokens for prefix in prefixes)
    }


SMALL_TALK = {
    "hi", "hello", "hey", "thanks", "thank", "ok", "okay", "bye", "goodbye", "good", "great", "nice", "cool", "yes", "yeah",
    "yep", "no", "nope", "sure", "morning", "afternoon", "evening", "night", "there", "lot", "much", "evotwin",
}


def is_small_talk(text: str) -> bool:
    """Greetings, thanks and bare yes/no replies, which need no personal context."""
    return all(token in SMALL_TALK for token in tokenize(text))


def lexical_similarity(query: str, text: str) -> float:
    """Binary cosine similarity between stemmed token sets (0..1)."""
    query_stems = {stem(token) for token in tokenize(query)}
    text_stems = {stem(token) for token in tokenize(text)}
    if not query_stems or not text_stems:
        return 0.0
    overlap = len(query_stems & text_stems)
    return overlap / math.sqrt(len(query_stems) * len(text_stems))


def stable_id(*parts: str) -> str:
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]
