"""Relevance scoring used by the Adaptive Context Construction Module (ACCM).

Two scorers are available:

* A lexical/topic scorer (always available, deterministic, no downloads). It
  maps text onto well-being topics and computes a token cosine similarity.
* An optional ChromaDB embedding scorer (``SEMANTIC_BACKEND=chroma``). Twin
  items are stored as vectors in a per-user collection and the query is
  compared by cosine distance. If ChromaDB or its embedding model is not
  available the ACCM silently falls back to the lexical scorer.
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
        "exercis", "workout", "movement", "activit", "train", "run", "jog", "walk", "sport", "cycl", "bike",
        "fitness", "gym", "yoga", "swim", "stretch", "step", "strength", "cardio", "hike", "danc", "pilates",
    ),
    "sleep": ("sleep", "rest", "tired", "fatigu", "recover", "insomni", "nap", "bedtime", "wake", "exhaust"),
    "nutrition": (
        "food", "diet", "eat", "meal", "nutri", "breakfast", "lunch", "dinner", "snack", "protein", "vegetarian",
        "vegan", "calori", "carb", "sugar", "fruit", "vegetabl", "cook", "recipe", "allerg",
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


class ChromaSemanticScorer:
    """Embedding similarity backed by a persistent ChromaDB collection per user."""

    _client = None
    _disabled = False

    def __init__(self, persist_directory: str):
        self.persist_directory = persist_directory

    def _get_client(self):
        if ChromaSemanticScorer._disabled:
            return None
        if ChromaSemanticScorer._client is None:
            try:
                import chromadb  # noqa: PLC0415 - optional dependency

                ChromaSemanticScorer._client = chromadb.PersistentClient(path=self.persist_directory)
            except Exception as exc:  # pragma: no cover - depends on local install
                logger.warning("ChromaDB unavailable (%s); using lexical relevance scoring.", type(exc).__name__)
                ChromaSemanticScorer._disabled = True
                return None
        return ChromaSemanticScorer._client

    def similarities(self, user_id: str, query: str, items: Iterable[tuple[str, str]]) -> Optional[dict[str, float]]:
        """Return {item_id: cosine similarity} or None when embeddings are unavailable."""
        items = list(items)
        client = self._get_client()
        if client is None or not items:
            return None
        try:
            collection = client.get_or_create_collection(
                name=f"twin_{stable_id(user_id)}", metadata={"hnsw:space": "cosine"}
            )
            ids = [item_id for item_id, _ in items]
            existing = set(collection.get(ids=ids)["ids"])
            missing = [(item_id, text) for item_id, text in items if item_id not in existing]
            if missing:
                collection.add(ids=[item_id for item_id, _ in missing], documents=[text for _, text in missing])
            result = collection.query(query_texts=[query], n_results=min(len(ids), collection.count()))
            scores: dict[str, float] = {}
            wanted = set(ids)
            for item_id, distance in zip(result["ids"][0], result["distances"][0]):
                if item_id in wanted:
                    scores[item_id] = max(0.0, min(1.0, 1.0 - float(distance)))
            return scores
        except Exception as exc:  # pragma: no cover - depends on model download / disk
            logger.warning("ChromaDB scoring failed (%s); using lexical relevance scoring.", type(exc).__name__)
            ChromaSemanticScorer._disabled = True
            return None
