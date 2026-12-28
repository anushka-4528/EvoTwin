"""Transparent field encryption for MongoDB collections.

``EncryptedDatabase`` wraps the Motor (or in-memory) database returned by
``get_db()``. For the collections and fields in ``ENCRYPTED_FIELDS`` it
encrypts values on insert/$set and decrypts them on read, so the rest of the
app works with plaintext and never stores sensitive health data in clear.

Encrypted values cannot be matched by the database. When a query filters on
an encrypted field, that condition is removed from the database query and
applied in Python after decryption. All such queries in the app are also
scoped by ``user_id``, so this stays cheap.
"""

from __future__ import annotations

from typing import Any, Iterable

from app.core.crypto import decrypt_value, encrypt_value

USER_HEALTH_FIELDS = {
    "health_history", "health_conditions", "health_conditions_other", "allergies", "allergies_other",
    "medications_status", "medications_details", "blood_pressure_systolic", "blood_pressure_diastolic",
    "heart_rate", "blood_glucose", "menstrual_cycle", "women_health_conditions", "women_health_conditions_other",
}

ENCRYPTED_FIELDS: dict[str, set[str]] = {
    "users": USER_HEALTH_FIELDS,
    "digital_twins": {"profile"},
    "memories": {"content", "relevant_when", "said", "concern"},
    "medical_reports": {"candidates", "filename"},
    "chat_sessions": {"title"},
    "messages": {"content", "context_used", "context_profile", "rpe_trace", "prompt_slots"},
    "context_profiles": {"query", "sections", "excluded", "conflicts"},
    "feedback": {"correction"},
    "memory_updates": {"memory_value"},
    "twin_history": {"summary", "new_value", "old_value", "pattern_key", "proposal"},
    "state_observations": {"state_key"},
    "concerns": {"name", "advice", "trend"},
    "health_logs": {"notes"},
}


def _encrypt_doc(document: dict[str, Any], fields: set[str]) -> dict[str, Any]:
    return {key: encrypt_value(value) if key in fields else value for key, value in document.items()}


def _decrypt_doc(document: dict[str, Any] | None, fields: set[str]) -> dict[str, Any] | None:
    if document is None:
        return None
    document = dict(document)  # never decrypt the stored object in place
    for key in fields & document.keys():
        document[key] = decrypt_value(document[key])
    return document


def _encrypt_update(update: dict[str, Any], fields: set[str]) -> dict[str, Any]:
    unsupported = set(update) - {"$set"}
    if unsupported and any(key in fields for op in unsupported for key in update[op]):
        raise ValueError(f"Only $set is supported on encrypted fields (got {sorted(unsupported)}).")
    if "$set" in update:
        return {**update, "$set": _encrypt_doc(update["$set"], fields)}
    return update


def _split(query: dict[str, Any] | None, fields: set[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    query = dict(query or {})
    post = {key: query.pop(key) for key in list(query) if key in fields}
    for key, value in post.items():
        if isinstance(value, dict):
            raise ValueError(f"Only equality filters are supported on encrypted field {key!r}.")
    return query, post


def _matches(document: dict[str, Any], post: dict[str, Any]) -> bool:
    return all(document.get(key) == value for key, value in post.items())


class EncryptedCursor:
    def __init__(self, cursor: Any, fields: set[str], post: dict[str, Any]):
        self._cursor = cursor
        self._fields = fields
        self._post = post

    def sort(self, *args: Any, **kwargs: Any) -> "EncryptedCursor":
        self._cursor = self._cursor.sort(*args, **kwargs)
        return self

    def limit(self, *args: Any) -> "EncryptedCursor":
        self._cursor = self._cursor.limit(*args)
        return self

    def __aiter__(self):
        self._iterator = self._cursor.__aiter__()
        return self

    async def __anext__(self):
        while True:
            document = await self._iterator.__anext__()
            document = _decrypt_doc(document, self._fields)
            if _matches(document, self._post):
                return document

    async def to_list(self, length: int | None = None) -> list[dict[str, Any]]:
        items = []
        async for document in self:
            items.append(document)
            if length is not None and len(items) >= length:
                break
        return items


class EncryptedCollection:
    def __init__(self, collection: Any, fields: set[str]):
        self._collection = collection
        self._fields = fields

    def __getattr__(self, name: str) -> Any:
        return getattr(self._collection, name)

    def find(self, query: dict[str, Any] | None = None, *args: Any, **kwargs: Any) -> EncryptedCursor:
        db_query, post = _split(query, self._fields)
        return EncryptedCursor(self._collection.find(db_query, *args, **kwargs), self._fields, post)

    async def find_one(self, query: dict[str, Any] | None = None, *args: Any, **kwargs: Any):
        db_query, post = _split(query, self._fields)
        if not post:
            return _decrypt_doc(await self._collection.find_one(db_query, *args, **kwargs), self._fields)
        async for document in self.find(query):
            return document
        return None

    async def _matching_ids(self, query: dict[str, Any] | None) -> list[Any] | None:
        """IDs matching a query with encrypted-field conditions, or None if it has none."""
        _, post = _split(query, self._fields)
        if not post:
            return None
        return [document["_id"] async for document in self.find(query)]

    async def insert_one(self, document: dict[str, Any], *args: Any, **kwargs: Any):
        return await self._collection.insert_one(_encrypt_doc(document, self._fields), *args, **kwargs)

    async def insert_many(self, documents: Iterable[dict[str, Any]], *args: Any, **kwargs: Any):
        return await self._collection.insert_many([_encrypt_doc(d, self._fields) for d in documents], *args, **kwargs)

    async def update_one(self, query: dict[str, Any], update: dict[str, Any], *args: Any, **kwargs: Any):
        update = _encrypt_update(update, self._fields)
        ids = await self._matching_ids(query)
        if ids is None:
            return await self._collection.update_one(query, update, *args, **kwargs)
        if not ids:
            return type("UpdateResult", (), {"matched_count": 0, "modified_count": 0})()
        return await self._collection.update_one({"_id": ids[0]}, update, *args, **kwargs)

    async def update_many(self, query: dict[str, Any], update: dict[str, Any], *args: Any, **kwargs: Any):
        update = _encrypt_update(update, self._fields)
        ids = await self._matching_ids(query)
        if ids is None:
            return await self._collection.update_many(query, update, *args, **kwargs)
        for object_id in ids:
            await self._collection.update_one({"_id": object_id}, update, *args, **kwargs)
        return type("UpdateResult", (), {"matched_count": len(ids), "modified_count": len(ids)})()

    async def delete_one(self, query: dict[str, Any], *args: Any, **kwargs: Any):
        ids = await self._matching_ids(query)
        if ids is None:
            return await self._collection.delete_one(query, *args, **kwargs)
        if not ids:
            return type("DeleteResult", (), {"deleted_count": 0})()
        return await self._collection.delete_one({"_id": ids[0]}, *args, **kwargs)

    async def delete_many(self, query: dict[str, Any], *args: Any, **kwargs: Any):
        ids = await self._matching_ids(query)
        if ids is None:
            return await self._collection.delete_many(query, *args, **kwargs)
        for object_id in ids:
            await self._collection.delete_one({"_id": object_id}, *args, **kwargs)
        return type("DeleteResult", (), {"deleted_count": len(ids)})()

    async def count_documents(self, query: dict[str, Any] | None = None, *args: Any, **kwargs: Any) -> int:
        db_query, post = _split(query, self._fields)
        if not post:
            return await self._collection.count_documents(db_query, *args, **kwargs)
        return len(await self.find(query).to_list())


class EncryptedDatabase:
    def __init__(self, database: Any):
        self._database = database

    def __getitem__(self, name: str) -> Any:
        collection = self._database[name]
        fields = ENCRYPTED_FIELDS.get(name)
        return EncryptedCollection(collection, fields) if fields else collection

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return self[name]

    @property
    def raw(self) -> Any:
        """The unwrapped database (for migrations and diagnostics)."""
        return self._database
