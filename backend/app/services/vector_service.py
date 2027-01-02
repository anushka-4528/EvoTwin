import logging
import os
import threading
from datetime import datetime
from typing import Any, Iterable

from app.core.config import get_settings

logger = logging.getLogger(__name__)

# Health details are encrypted at rest in MongoDB. ChromaDB must hold document
# text to embed it, so these categories are never indexed; the ACCM includes
# them through its safety-topic rules instead.
SENSITIVE_CATEGORIES = {"health_condition", "health_history", "allergy", "medication", "health_measurement", "women_health", "health_pattern",
                        "health_fact", "private_fact", "medical_report_excerpt", "symptom", "state", "mood"}


def is_indexable(memory: dict[str, Any]) -> bool:
    """Whether a memory may be written to ChromaDB. Notes for today often say how the user feels, so none are."""
    return str(memory.get("category") or "") not in SENSITIVE_CATEGORIES and memory.get("memory_type") != "session"


class VectorMemoryService:
    def __init__(self) -> None:
        self._client = None
        self._collection = None
        self._embedding_function = None
        self._client_lock = threading.Lock()
        self._collection_lock = threading.Lock()
        self._embedding_lock = threading.Lock()
        self._similarity_cache: dict[str, Any] = {}

    def _get_client(self):
        if self._client is not None:
            return self._client
        if os.environ.get("PYTEST_CURRENT_TEST"):
            return None

        with self._client_lock:
            if self._client is not None:
                return self._client
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            settings = get_settings()
            chroma_settings = ChromaSettings(anonymized_telemetry=False)
            try:
                if settings.chroma_host.lower() in {"embedded", "persistent"}:
                    self._client = chromadb.PersistentClient(path=settings.chroma_persist_directory, settings=chroma_settings)
                else:
                    self._client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port, settings=chroma_settings)
                    self._client.heartbeat()
                return self._client
            except Exception as exc:
                logger.warning("ChromaDB unavailable: %s", type(exc).__name__)
                return None

    def _get_collection(self):
        if self._collection is not None:
            return self._collection
        if os.environ.get("PYTEST_CURRENT_TEST"):
            return None

        with self._collection_lock:
            if self._collection is not None:
                return self._collection
            client = self._get_client()
            if client is None:
                return None
            try:
                self._collection = client.get_or_create_collection(
                    name="evotwin_memories",
                    metadata={"hnsw:space": "cosine"},
                )
                return self._collection
            except Exception as exc:
                logger.warning("ChromaDB collection unavailable: %s", type(exc).__name__)
                return None

    def _get_embedding_function(self):
        if self._embedding_function is not None:
            return self._embedding_function
        if not self._embedding_lock.acquire(blocking=False):
            return None
        try:
            if self._embedding_function is not None:
                return self._embedding_function
            try:
                from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

                self._embedding_function = SentenceTransformerEmbeddingFunction(
                    model_name="all-MiniLM-L6-v2",
                    device="cpu",
                )
                return self._embedding_function
            except Exception as exc:
                logger.warning("SentenceTransformer embeddings unavailable: %s", type(exc).__name__)
                return None
        finally:
            self._embedding_lock.release()

    def upsert_memory(self, memory: dict[str, Any]) -> bool:
        collection = self._get_collection()
        memory_id = str(memory.get("id") or memory.get("_id") or "")
        user_id = str(memory.get("user_id") or "")
        content = str(memory.get("content") or "").strip()
        if collection is None or not memory_id or not user_id or not content:
            return False
        if not is_indexable(memory):
            # Nothing to index; remove any copy indexed before this rule existed.
            self.delete_memory(memory_id)
            return True
        embedding_function = self._get_embedding_function()
        if embedding_function is None:
            return False

        expires_at = memory.get("expires_at")
        expires_text = expires_at.isoformat() if hasattr(expires_at, "isoformat") else str(expires_at or "")
        metadata = {
            "user_id": user_id,
            "memory_id": memory_id,
            "memory_type": str(memory.get("memory_type") or "long_term"),
            "category": str(memory.get("category") or "memory"),
            "source_reference": str(memory.get("source_reference") or ""),
            "active": bool(memory.get("active", True)),
            "confidence": float(memory.get("confidence", 0.5)),
            "importance": float(memory.get("importance", 0.5)),
            "created_at": memory.get("created_at").isoformat() if hasattr(memory.get("created_at"), "isoformat") else "",
            "updated_at": memory.get("updated_at").isoformat() if hasattr(memory.get("updated_at"), "isoformat") else "",
            "expires_at": expires_text,
        }
        try:
            embeddings = embedding_function([content])
            collection.upsert(
                ids=[memory_id],
                documents=[content],
                embeddings=embeddings,
                metadatas=[metadata],
            )
            return True
        except Exception as exc:
            logger.warning("Could not update vector memory %s", type(exc).__name__)
            return False

    def similarities(self, query: str, texts: list[str]) -> list[float]:
        """Cosine similarity of the query to texts, computed in memory only (nothing is written to ChromaDB),
        so it can also be used for private details that are never indexed."""
        embed = self._get_embedding_function() if texts and query.strip() else None
        if embed is None:
            return []
        try:
            import numpy as np  # noqa: PLC0415

            missing = [text for text in dict.fromkeys(texts) if text not in self._similarity_cache]
            vectors = embed([query, *missing])
            if len(self._similarity_cache) > 2000:
                self._similarity_cache = {text: self._similarity_cache[text] for text in texts if text in self._similarity_cache}
            self._similarity_cache.update(zip(missing, vectors[1:]))
            q = np.asarray(vectors[0], dtype=float)
            return [float(np.dot(q, v) / (np.linalg.norm(q) * np.linalg.norm(v) or 1.0))
                    for v in (np.asarray(self._similarity_cache[text], dtype=float) for text in texts)]
        except Exception as exc:
            logger.warning("Similarity scoring failed: %s", type(exc).__name__)
            return []

    def delete_memory(self, memory_id: str) -> bool:
        collection = self._get_collection()
        if collection is None:
            return False
        try:
            collection.delete(ids=[memory_id])
            return True
        except Exception as exc:
            logger.warning("Could not delete vector memory %s", type(exc).__name__)
            return False

    def deactivate_session_memories(self, user_id: str) -> bool:
        collection = self._get_collection()
        if collection is None:
            return False
        try:
            found = collection.get(
                where={"$and": [{"user_id": user_id}, {"memory_type": "session"}]},
                include=["metadatas"],
            )
            ids = found.get("ids", [])
            metadatas = found.get("metadatas") or []
            for index, memory_id in enumerate(ids):
                metadata = dict(metadatas[index] if index < len(metadatas) else {})
                metadata["active"] = False
                collection.update(ids=[memory_id], metadatas=[metadata])
            return True
        except Exception as exc:
            logger.warning("Could not deactivate session vectors %s", type(exc).__name__)
            return False

    def delete_user_memories(self, user_id: str) -> bool:
        collection = self._get_collection()
        if collection is None:
            return False
        try:
            found = collection.get(where={"user_id": user_id}, include=["metadatas"])
            ids = found.get("ids", [])
            if ids:
                collection.delete(ids=ids)
            return True
        except Exception as exc:
            logger.warning("Could not delete user vectors %s", type(exc).__name__)
            return False

    def semantic_search(self, user_id: str, query: str, limit: int = 8) -> list[dict[str, Any]]:
        collection = self._get_collection()
        if collection is None or not query.strip():
            return []
        try:
            embedding_function = self._get_embedding_function()
            if embedding_function is None:
                return []
            results = collection.query(
                query_embeddings=embedding_function([query]),
                n_results=max(limit * 3, limit),
                where={"user_id": user_id},
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            logger.warning("Semantic memory search failed: %s", type(exc).__name__)
            return []

        now = datetime.utcnow()
        items: list[dict[str, Any]] = []
        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        for index, memory_id in enumerate(ids):
            metadata = dict(metadatas[index] if index < len(metadatas) else {})
            if str(metadata.get("user_id")) != str(user_id):
                continue
            if not bool(metadata.get("active", True)):
                continue
            expires_text = str(metadata.get("expires_at") or "")
            if expires_text:
                try:
                    expires_at = datetime.fromisoformat(expires_text)
                    if expires_at.tzinfo is not None:
                        expires_at = expires_at.replace(tzinfo=None)
                    if expires_at <= now:
                        continue
                except ValueError:
                    pass
            distance = float(distances[index] if index < len(distances) else 1.0)
            similarity = max(0.0, min(1.0, 1.0 - distance))
            items.append({
                "id": memory_id,
                "memory_id": memory_id,
                "user_id": user_id,
                "memory_type": str(metadata.get("memory_type") or "long_term"),
                "category": str(metadata.get("category") or "memory"),
                "content": str(documents[index] if index < len(documents) else ""),
                "confidence": float(metadata.get("confidence", 0.5)),
                "importance": float(metadata.get("importance", 0.5)),
                "created_at": metadata.get("created_at"),
                "updated_at": metadata.get("updated_at"),
                "semantic_similarity": similarity,
                "source": "semantic_memory",
            })
            if len(items) >= limit:
                break
        return items


vector_memory_service = VectorMemoryService()
