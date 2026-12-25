"""Guideline retrieval (RAG) for the RPE's Justification & Grounding module.

Built with LlamaIndex over a ChromaDB collection:

* Sources: every ``.md``, ``.txt`` or ``.pdf`` file in ``backend/data/guidelines``
  (vetted public-health documents added by the team, e.g. WHO fact sheets),
  plus the curated entries in ``knowledge_base.GUIDELINES``.
* Embeddings: sentence-transformers/all-MiniLM-L6-v2 (the same local model as
  the memory index; no API calls).
* Query time: the user's question and detected domain retrieve the top
  matching passages above a similarity threshold. These are the only facts
  the model may cite.

If LlamaIndex, ChromaDB or the embedding model is unavailable (or under
tests), it falls back to the curated topic lookup, so answers never lose
their grounding.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any, Optional

from app.services.knowledge_base import GUIDELINES, grounding_for

logger = logging.getLogger(__name__)

GUIDELINE_DIR = Path(__file__).resolve().parents[2] / "data" / "guidelines"
COLLECTION = "evotwin_guidelines"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MIN_SIMILARITY = 0.40
# Keep only passages close to the best match, so weak neighbours are not cited.
RELATIVE_MARGIN = 0.10
TOP_K = 3

_lock = threading.Lock()
_index = None
_status: dict[str, Any] = {"state": "not_loaded"}


def _documents():
    from llama_index.core import Document, SimpleDirectoryReader  # noqa: PLC0415

    documents = [
        Document(text=entry["fact"], metadata={"title": entry["title"], "publisher": entry["publisher"],
                                                "url": entry["url"], "topic": topic, "origin": "curated"})
        for topic, entries in GUIDELINES.items() for entry in entries
    ]
    files = [p for p in GUIDELINE_DIR.glob("**/*") if p.suffix.lower() in {".md", ".txt", ".pdf"} and p.name.lower() != "readme.md"] if GUIDELINE_DIR.exists() else []
    if files:
        for document in SimpleDirectoryReader(input_files=[str(p) for p in files]).load_data():
            name = Path(document.metadata.get("file_name", "document")).stem.replace("_", " ")
            document.metadata.setdefault("title", name)
            document.metadata.setdefault("publisher", document.metadata.get("publisher", "Guideline document"))
            document.metadata.setdefault("url", "")
            document.metadata["origin"] = "document"
            documents.append(document)
    return documents, len(files)


def _build(force: bool = False):
    global _index
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    from llama_index.core import Settings, StorageContext, VectorStoreIndex  # noqa: PLC0415
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding  # noqa: PLC0415
    from llama_index.vector_stores.chroma import ChromaVectorStore  # noqa: PLC0415

    from app.services.vector_service import vector_memory_service  # noqa: PLC0415

    client = vector_memory_service._get_client()
    if client is None:
        raise RuntimeError("ChromaDB is unavailable")
    Settings.llm = None
    Settings.embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL)
    if force:
        try:
            client.delete_collection(COLLECTION)
        except Exception:  # collection may not exist yet
            pass
    collection = client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    vector_store = ChromaVectorStore(chroma_collection=collection)
    if collection.count() == 0:
        documents, file_count = _documents()
        storage = StorageContext.from_defaults(vector_store=vector_store)
        _index = VectorStoreIndex.from_documents(documents, storage_context=storage)
        _status.update(state="ready", documents=len(documents), guideline_files=file_count)
    else:
        _index = VectorStoreIndex.from_vector_store(vector_store)
        _status.update(state="ready", chunks=collection.count())
    return _index


def _get_index():
    if _index is not None:
        return _index
    with _lock:
        if _index is not None:
            return _index
        try:
            return _build()
        except Exception as exc:
            logger.warning("Guideline index unavailable (%s); using curated grounding.", type(exc).__name__)
            _status.update(state="unavailable", error=type(exc).__name__)
            return None


def rebuild_knowledge_index() -> dict[str, Any]:
    global _index
    with _lock:
        _index = None
        try:
            _build(force=True)
        except Exception as exc:
            _status.update(state="unavailable", error=type(exc).__name__)
    return dict(_status)


def knowledge_index_status() -> dict[str, Any]:
    return {**_status, "guideline_dir": str(GUIDELINE_DIR), "embedding_model": EMBED_MODEL}


def retrieve_guidelines(query: str, topics: set[str], urgent: bool = False, top_k: int = TOP_K) -> list[dict[str, str]]:
    """Grounding passages for a question: retrieved by LlamaIndex, or curated as a fallback."""
    curated = grounding_for(topics | ({"symptom"} if urgent else set()))
    index = _get_index()
    if index is None:
        return curated
    try:
        nodes = index.as_retriever(similarity_top_k=top_k * 2).retrieve(f"{query} ({', '.join(sorted(topics))})")
    except Exception as exc:
        logger.warning("Guideline retrieval failed (%s); using curated grounding.", type(exc).__name__)
        return curated
    passages: list[dict[str, str]] = []
    best = max((float(node.score or 0.0) for node in nodes), default=0.0)
    for node in nodes:
        score = float(node.score or 0.0)
        if score < best - RELATIVE_MARGIN:
            continue
        text = " ".join(node.node.get_content().split())[:600]
        if score < MIN_SIMILARITY or any(p["fact"] == text for p in passages):
            continue
        meta = node.node.metadata
        if meta.get("topic") and topics and meta["topic"] not in topics and score < 0.6:
            continue  # off-topic curated passage
        passages.append({"fact": text, "title": str(meta.get("title", "Guideline")), "publisher": str(meta.get("publisher", "")),
                         "url": str(meta.get("url", "")), "score": round(score, 3), "retrieval": "llamaindex"})
        if len(passages) >= top_k:
            break
    if urgent:
        # Emergency guidance is always included for red-flag messages.
        emergency = GUIDELINES["symptom"][0]
        if not any(p["title"] == emergency["title"] for p in passages):
            passages.insert(0, {**emergency, "retrieval": "curated"})
    return passages[:top_k] or curated


def warm_up() -> Optional[dict[str, Any]]:
    """Build or load the index ahead of the first question (called at startup)."""
    _get_index()
    return knowledge_index_status()
