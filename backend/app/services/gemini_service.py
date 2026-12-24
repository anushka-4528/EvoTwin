import asyncio
import json
import logging
from typing import Any

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class GeminiConfigurationError(RuntimeError):
    pass


class GeminiUnavailableError(RuntimeError):
    pass


def _status_code(error: Exception) -> int | None:
    value = getattr(error, "status_code", None) or getattr(error, "code", None)
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _is_retryable(error: Exception) -> bool:
    if _status_code(error) in {408, 429, 500, 502, 503, 504}:
        return True
    return isinstance(error, (ConnectionError, asyncio.TimeoutError)) or type(error).__name__ in {
        "ConnectError",
        "ConnectTimeout",
        "ReadTimeout",
        "RemoteProtocolError",
    }


def validate_gemini_response(raw_text: str) -> dict[str, Any]:
    text = (raw_text or "").strip()
    if not text:
        raise GeminiUnavailableError("Gemini returned an empty response")
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise GeminiUnavailableError("Gemini returned an invalid response") from exc

    if not isinstance(payload, dict):
        raise GeminiUnavailableError("Gemini returned a response with an invalid structure")
    required = {
        "response_text",
        "personalized_observations",
        "recommendations",
        "rationale",
        "uncertainty",
        "safety_notice",
    }
    if not required.issubset(payload):
        raise GeminiUnavailableError("Gemini response is missing required fields")
    for field in ("response_text", "rationale", "uncertainty", "safety_notice"):
        if not isinstance(payload[field], str) or not payload[field].strip():
            raise GeminiUnavailableError(f"Gemini field '{field}' is empty or invalid")
    if len(payload["response_text"]) > 7000:
        raise GeminiUnavailableError("Gemini response exceeds the allowed size")

    payload.setdefault("evidence_sources", [])
    payload.setdefault("follow_up_question", None)
    for field in ("personalized_observations", "recommendations", "evidence_sources"):
        if not isinstance(payload[field], list):
            raise GeminiUnavailableError(f"Gemini field '{field}' has an invalid type")
    if not all(isinstance(item, str) for item in payload["personalized_observations"] + payload["recommendations"]):
        raise GeminiUnavailableError("Gemini response lists contain invalid items")
    if not all(isinstance(item, dict) for item in payload["evidence_sources"]):
        raise GeminiUnavailableError("Gemini evidence sources contain invalid items")
    if payload["follow_up_question"] is not None and not isinstance(payload["follow_up_question"], str):
        raise GeminiUnavailableError("Gemini follow-up question has an invalid type")
    return payload


async def generate_gemini_response(system_prompt: str, user_prompt: str) -> dict[str, Any]:
    settings = get_settings()
    api_key = settings.gemini_api_key.strip()
    if not api_key or "replace-with" in api_key.lower() or "your-" in api_key.lower():
        raise GeminiConfigurationError("Gemini API key is not configured")

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise GeminiUnavailableError("The official Google GenAI SDK is not installed") from exc

    try:
        client = genai.Client(api_key=api_key)
    except Exception as exc:
        logger.warning("Gemini client initialization failed: %s", type(exc).__name__)
        raise GeminiConfigurationError("Gemini client could not be initialized") from exc
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=0.3,
        max_output_tokens=1200,
    )
    model_candidates = list(dict.fromkeys((
        settings.gemini_model,
        "gemini-2.5-flash",
        "gemini-2.0-flash",
    )))
    last_model_not_found = False
    for model in model_candidates:
        for attempt in range(2):
            try:
                response = await asyncio.wait_for(
                    client.aio.models.generate_content(
                        model=model,
                        contents=user_prompt,
                        config=config,
                    ),
                    timeout=settings.gemini_timeout_seconds,
                )
                return validate_gemini_response(getattr(response, "text", "") or "")
            except asyncio.TimeoutError as exc:
                if attempt == 0:
                    logger.warning("Gemini request timed out; retrying once")
                    await asyncio.sleep(0.5)
                    continue
                raise GeminiUnavailableError("Gemini request timed out") from exc
            except GeminiUnavailableError:
                raise
            except Exception as exc:
                code = _status_code(exc)
                error_text = str(exc).lower()
                if code in {401, 403} or any(token in error_text for token in (
                    "api key", "unauthenticated", "permission denied", "invalid authentication",
                )):
                    raise GeminiConfigurationError("Gemini API key is invalid or lacks access") from exc
                model_not_found = (
                    code == 404
                    or ("model" in error_text and "not found" in error_text)
                    or "is not supported" in error_text
                )
                if model_not_found:
                    last_model_not_found = True
                    break
                if _is_retryable(exc) and attempt == 0:
                    logger.warning("Gemini request failed transiently (%s); retrying once", type(exc).__name__)
                    await asyncio.sleep(0.5)
                    continue
                logger.warning("Gemini request failed: %s", type(exc).__name__)
                raise GeminiUnavailableError("Gemini is temporarily unavailable") from exc
        if last_model_not_found:
            continue
    if last_model_not_found:
        raise GeminiUnavailableError("No configured Gemini model is available")
    raise GeminiUnavailableError("Gemini is temporarily unavailable")
