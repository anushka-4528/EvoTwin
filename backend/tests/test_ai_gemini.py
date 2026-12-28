import json

import httpx
import pytest

from app.core.config import get_settings
from app.services.accm import construct_context
from app.services.ai_gemini import GeminiAPIError, generate_gemini_response
from app.services.rpe import build_responsible_prompt


@pytest.mark.asyncio
async def test_generate_gemini_response_sends_relevant_context(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    requests = []
    original_async_client = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={
            "candidates": [{
                "content": {
                    "parts": [{
                        "text": json.dumps({
                            "response_text": "Try a comfortable walk.",
                            "personalized_observations": ["Walking is one of your preferred activities."],
                            "recommendations": ["Take a short walk if it feels comfortable."],
                            "rationale": "This follows your stated preference.",
                            "uncertainty": "This may not fit every day.",
                            "follow_up_question": "Would a shorter walk be easier?",
                        })
                    }]
                }
            }]
        })

    class MockAsyncClient:
        def __init__(self, **kwargs):
            self.client = original_async_client(transport=httpx.MockTransport(handler), **kwargs)

        async def __aenter__(self):
            return await self.client.__aenter__()

        async def __aexit__(self, *args):
            return await self.client.__aexit__(*args)

    monkeypatch.setattr("app.services.ai_gemini.httpx.AsyncClient", MockAsyncClient)
    profile = construct_context("What activity could I do?", {"preferred_activities": ["Walking"], "avoided_activities": ["Running"]})
    prompt = build_responsible_prompt("What activity could I do?", profile)
    history = [{"role": "user", "content": "I prefer walking."}]

    response = await generate_gemini_response(prompt, history)

    assert response["response_text"] == "Try a comfortable walk.\n\nWould a shorter walk be easier?"
    assert response["evidence_sources"] and response["evidence_sources"][0]["publisher"] == "World Health Organization"
    assert requests[0].headers["x-goog-api-key"] == "test-key"
    request_body = json.loads(requests[0].content)
    assert request_body["contents"][0] == {"role": "user", "parts": [{"text": "I prefer walking."}]}
    user_content = request_body["contents"][-1]["parts"][0]["text"]
    assert "Preferred activities: Walking" in user_content
    assert "User preferences:" in user_content
    system_instruction = request_body["systemInstruction"]["parts"][0]["text"]
    assert "Ask exactly one focused" in system_instruction
    assert "disclaimer-only referral" in system_instruction
    assert "2-4 common, relevant possibilities" in system_instruction
    assert "Take on the role this request calls for" in system_instruction
    assert "Never suggest these activities, which the user avoids: Running." in system_instruction


@pytest.mark.asyncio
async def test_generate_gemini_response_requires_api_key(monkeypatch):
    monkeypatch.setattr(get_settings(), "gemini_api_key", "")

    with pytest.raises(GeminiAPIError, match="GEMINI_API_KEY is not configured"):
        await generate_gemini_response(build_responsible_prompt("Hello", construct_context("Hello", {})))
