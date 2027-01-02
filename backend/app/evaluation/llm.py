
"""Gemini client for the evaluation harness.

* Every call is cached on disk (SQLite) keyed by the full request.
* Cached calls can be explicitly refreshed when a fresh API response is needed.
* 429 / 5xx responses are retried with exponential backoff.
* Requests are throttled per model and run with bounded concurrency.
* Token usage is counted per model.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import sqlite3
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import httpx

from app.core.config import get_settings

logger = logging.getLogger(__name__)

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
RETRYABLE = {408, 429, 500, 502, 503, 504}
MAX_WAIT_SECONDS = 600


class LLMError(RuntimeError):
    pass


class QuotaExhausted(LLMError):
    """The server asked to wait longer than MAX_WAIT_SECONDS."""


@dataclass
class LLMResult:
    text: str
    payload: dict[str, Any]
    cached: bool
    usage: dict[str, int] = field(default_factory=dict)


class _RateLimiter:
    def __init__(self, rpm: int):
        self.interval = 60.0 / max(1, rpm)
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        async with self._lock:
            now = time.monotonic()
            if self._next > now:
                await asyncio.sleep(self._next - now)
            self._next = max(now, self._next) + self.interval


class LLMClient:
    def __init__(self, cache_path: Path, rpm: Optional[dict[str, int]] = None, concurrency: int = 4,
                 max_retries: int = 8, timeout: float = 600.0):
        self.cache_path = cache_path
        self.refresh_cache = refresh_cache
        cache_path.parent.mkdir(parents=True, exist_ok=True)

        self._db = sqlite3.connect(cache_path, check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS calls "
            "(key TEXT PRIMARY KEY, model TEXT, purpose TEXT, "
            "payload TEXT, usage TEXT, created REAL)"
        )
        self._db.commit()

        self._db_lock = threading.Lock()
        self.rpm = rpm or {}
        self.concurrency = concurrency

        self._limiters: dict[tuple[int, str], _RateLimiter] = {}
        self._semaphores: dict[int, asyncio.Semaphore] = {}
        self._loop_lock = threading.Lock()

        self.max_retries = max_retries
        self.timeout = timeout
        self.usage: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.calls = defaultdict(int)
        self.cache_hits = 0

        self.served_models: dict[str, dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )

        settings = get_settings()
        self.api_key = settings.gemini_api_key.strip()

    def _limiter(self, model: str) -> _RateLimiter:
        key = (id(asyncio.get_running_loop()), model)

        with self._loop_lock:
            if key not in self._limiters:
                self._limiters[key] = _RateLimiter(
                    self.rpm.get(model, 30)
                )
            return self._limiters[key]

    def _semaphore(self) -> asyncio.Semaphore:
        key = id(asyncio.get_running_loop())

        with self._loop_lock:
            if key not in self._semaphores:
                self._semaphores[key] = asyncio.Semaphore(
                    self.concurrency
                )
            return self._semaphores[key]

    @staticmethod
    def _key(model: str, body: dict[str, Any]) -> str:
        request = {"model": model, "body": body}
        serialized = json.dumps(
            request,
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(serialized.encode()).hexdigest()

    def _record_usage(
        self,
        model: str,
        payload: dict[str, Any],
    ) -> dict[str, int]:
        meta = payload.get("usageMetadata", {})

        usage = {
            "prompt": int(meta.get("promptTokenCount", 0)),
            "output": int(meta.get("candidatesTokenCount", 0)),
            "thinking": int(meta.get("thoughtsTokenCount", 0)),
        }

        for key, value in usage.items():
            self.usage[model][key] += value

        return usage

    async def call(
        self,
        model: str,
        body: dict[str, Any],
        purpose: str = "",
        refresh: bool = False,
    ) -> LLMResult:
        """Call Gemini, optionally bypassing an existing cached response."""

        refresh = refresh or self.refresh_cache
        key = self._key(model, body)
        with self._db_lock:
            row = self._db.execute(
                "SELECT payload, usage FROM calls WHERE key = ?",
                (key,),
            ).fetchone()

        if row and not refresh:
            self.cache_hits += 1
            payload = json.loads(row[0])

            return LLMResult(
                text=_text(payload),
                payload=payload,
                cached=True,
                usage=json.loads(row[1]),
            )

        if not self.api_key:
            raise LLMError("GEMINI_API_KEY is not configured.")

        async with self._semaphore():
            payload = await self._post(model, body)

        usage = self._record_usage(model, payload)
        self.calls[model] += 1
        self.served_models[model][
            payload.get("modelVersion", "unknown")
        ] += 1

        with self._db_lock:
            self._db.execute(
                "INSERT OR REPLACE INTO calls "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    key,
                    model,
                    purpose,
                    json.dumps(payload),
                    json.dumps(usage),
                    time.time(),
                ),
            )
            self._db.commit()

        return LLMResult(
            text=_text(payload),
            payload=payload,
            cached=False,
            usage=usage,
        )

    async def _post(
        self,
        model: str,
        body: dict[str, Any],
    ) -> dict[str, Any]:
        delay = 5.0

        for attempt in range(self.max_retries + 1):
            await self._limiter(model).wait()

            try:
                async with httpx.AsyncClient(
                    timeout=self.timeout
                ) as client:
                    response = await client.post(
                        API_URL.format(model=model),
                        headers={
                            "x-goog-api-key": self.api_key
                        },
                        json=body,
                    )

            except httpx.RequestError as exc:
                if attempt == self.max_retries:
                    raise LLMError(
                        f"Gemini unreachable: {type(exc).__name__}"
                    ) from exc

                logger.warning(
                    "Gemini %s: %s; retrying in %.0fs",
                    model,
                    type(exc).__name__,
                    delay,
                )
                await asyncio.sleep(delay)
                delay = min(delay * 2, 120)
                continue

            if response.status_code == 200:
                payload = response.json()

                if not payload.get("candidates"):
                    raise LLMError(
                        "Gemini returned no candidates "
                        f"(blocked: {payload.get('promptFeedback')})"
                    )

                return payload

            if (
                response.status_code in RETRYABLE
                and attempt < self.max_retries
            ):
                wait = _retry_delay(response) or delay

                if wait > MAX_WAIT_SECONDS:
                    raise QuotaExhausted(
                        f"Gemini {model} quota exhausted; "
                        f"retry requested in {wait / 3600:.1f} h. "
                        "Re-run later; finished calls are cached."
                    )

                logger.warning(
                    "Gemini %s returned %s; retrying in %.0fs",
                    model,
                    response.status_code,
                    wait,
                )
                await asyncio.sleep(wait)
                delay = min(delay * 2, 120)
                continue

            raise LLMError(
                f"Gemini {model} failed with HTTP "
                f"{response.status_code}: {response.text[:300]}"
            )

        raise LLMError("Gemini retries exhausted")

    async def generate(self, model: str, user: str, system: Optional[str] = None,
                       history: Optional[list[dict[str, str]]] = None, json_mode: bool = False,
                       temperature: Optional[float] = None, max_output_tokens: int = 4096,
                       extra_parts: Optional[list[dict[str, Any]]] = None, purpose: str = "") -> LLMResult:
        body: dict[str, Any] = {"contents": [
            *[{"role": "model" if turn["role"] == "assistant" else "user", "parts": [{"text": turn["content"]}]}
              for turn in (history or []) if turn.get("content")],
            {"role": "user", "parts": [{"text": user}, *(extra_parts or [])]},
        ]}
        if system:
            body["systemInstruction"] = {
                "parts": [{"text": system}]
            }

        config: dict[str, Any] = {
            "maxOutputTokens": max_output_tokens
        }

        if json_mode:
            config["responseMimeType"] = "application/json"

        if temperature is not None:
            config["temperature"] = temperature

        body["generationConfig"] = config
        return await self.call(model, body, purpose)

    def report(self) -> dict[str, Any]:
        return {
            "api_calls": dict(self.calls),
            "cache_hits": self.cache_hits,
            "served_models": {
                model: dict(versions)
                for model, versions in self.served_models.items()
            },
            "tokens": {
                model: dict(counts)
                for model, counts in self.usage.items()
            },
        }


def _text(payload: dict[str, Any]) -> str:
    try:
        parts = payload["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError, TypeError):
        return ""

    return "".join(
        part.get("text", "")
        for part in parts
        if not part.get("thought")
    )


def _retry_delay(response: httpx.Response) -> Optional[float]:
    header = response.headers.get("retry-after")

    if header and header.replace(".", "", 1).isdigit():
        return float(header)

    match = re.search(
        r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"',
        response.text,
    )
    return float(match.group(1)) + 1 if match else None


def parse_json(text: str) -> dict[str, Any]:
    """Parse a JSON object from model output (tolerates code fences)."""

    cleaned = text.strip()

    if cleaned.startswith("```"):
        cleaned = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            cleaned,
        )

    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.S)

        if not match:
            raise

        value = json.loads(match.group(0))

    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")

    return value
