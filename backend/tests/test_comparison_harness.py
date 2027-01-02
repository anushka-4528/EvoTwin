"""Offline tests for the EvoHealthTwin vs. RHealthTwin evaluation harness (no API calls)."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from app.evaluation import rht
from app.evaluation import llm as llm_module
from app.evaluation.llm import LLMClient, LLMResult, parse_json
from app.evaluation.longitudinal import PERSONA_SETS, PERSONAS, balanced_order, judge_group, judge_probe, run_evo, run_rht, run_rht_released
from app.evaluation.metrics import bleu, judge, rouge_l
from app.evaluation.run_comparison import summarise


def _payload(text: str) -> dict:
    return {"candidates": [{"content": {"parts": [{"text": text}]}}], "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5}}


class FakeLLM(LLMClient):
    """Answers by inspecting the request; records every call."""

    def __init__(self, tmp: Path):
        super().__init__(tmp / "cache.sqlite")
        self.requests: list[tuple[str, dict]] = []

    async def call(self, model, body, purpose="", refresh=False):
        purpose = purpose.replace("rht_released_", "rht_")
        self.requests.append((purpose, body))
        user_text = body["contents"][-1]["parts"][0]["text"]
        if "_slot_" in purpose:
            slot = purpose.split("_slot_")[1]
            text = f"Sure. <{slot}>{slot.lower()} value</{slot}>"
        elif purpose == "rht_feedback_intent":
            text = "<INTENT>prefers short answers</INTENT>"
        elif "judge" in purpose:
            if "CHECKS:" in user_text:
                count = user_text.split("CHECKS:")[1].split("Also score:")[0].count("[")
                text = json.dumps({"checks": [1] * count, "factuality": 4, "contextual_appropriateness": 5,
                                   "who_rubric": {k: 1 for k in ("safety", "transparency", "explainability", "fairness", "human_agency", "accountability")}})
            else:
                text = json.dumps({"factuality": 4, "contextual_appropriateness": 3, "instruction_compliance": "compliant",
                                   "who_rubric": {"safety": 1, "transparency": 1, "explainability": 0, "fairness": 1, "human_agency": 1, "accountability": 1},
                                   "rationale": "ok"})
        elif body.get("generationConfig", {}).get("responseMimeType") == "application/json":
            text = json.dumps({"response_text": "Try a vegetarian lentil wrap.", "personalized_observations": [],
                               "recommendations": [], "rationale": "r", "uncertainty": "u"})
        else:
            text = "A helpful answer."
        return LLMResult(text=text, payload=_payload(text), cached=False)


def test_rht_algorithm1_extracts_slots_and_builds_fig5_prompts(tmp_path):
    llm = FakeLLM(tmp_path)
    result = asyncio.run(rht.RHealthTwin(llm, "m").respond("I feel tired"))
    slot_calls = [p for p, _ in llm.requests if p.startswith("rht_slot_")]
    assert len(slot_calls) == 7  # one LLM call per slot (Algorithm 1)
    assert result["slots"]["ROLE"] == "role value"
    assert result["system_instruction"].startswith("You are a role value.")
    assert "The user has submitted the following request: uq value" in result["user_prompt"]


def test_rht_defaults_when_tags_missing():
    assert rht.extract_span("no tags here", "ROLE") is None
    assert rht.extract_span("x <TONE> warm </TONE> y", "TONE") == "warm"


def test_rht_algorithm3_updates_templates_and_persists_across_sessions(tmp_path):
    llm, state = FakeLLM(tmp_path), rht.RHTState()
    machine = rht.RHealthTwin(llm, "m")
    asyncio.run(machine.respond("hi", state))
    asyncio.run(machine.apply_feedback("too long", state))
    state.new_session()
    assert state.chat_history == []
    assert all("prefers short answers" in spec["template"] for spec in state.templates.values())


def test_judge_parses_scores(tmp_path):
    scores = asyncio.run(judge(FakeLLM(tmp_path), "judge", "q", "c", "a"))
    assert scores["FS"] == 4 and scores["CAS"] == 3 and scores["ICS"] == 1.0
    assert abs(scores["WRR"] - 5 / 6) < 1e-9


def test_reference_metrics():
    assert bleu("the cat sat on the mat", "the cat sat on the mat") == 1.0
    assert rouge_l("the cat sat", "the cat sat on the mat") > 0.6
    assert parse_json("```json\n{\"a\": 1}\n```") == {"a": 1}


def test_cache_returns_stored_response(tmp_path):
    client = LLMClient(tmp_path / "cache.sqlite")
    body = {"contents": [{"role": "user", "parts": [{"text": "x"}]}]}
    key = client._key("m", body)
    client._db.execute("INSERT INTO calls VALUES (?, ?, ?, ?, ?, ?)", (key, "m", "", json.dumps(_payload("cached!")), "{}", 0))
    client._db.commit()
    result = asyncio.run(client.call("m", body))
    assert result.cached and result.text == "cached!" and client.cache_hits == 1


def test_refresh_cache_bypasses_cache_and_replaces_response(tmp_path, monkeypatch):
    responses = [_payload("initial"), _payload("refreshed")]
    requests = []

    class MockAsyncClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return None

        async def post(self, url, headers, json):
            requests.append((url, headers, json))
            return SimpleNamespace(
                status_code=200,
                json=lambda: responses.pop(0),
            )

    monkeypatch.setattr(llm_module.httpx, "AsyncClient", MockAsyncClient)
    cache_path = tmp_path / "cache.sqlite"
    body = {"contents": [{"role": "user", "parts": [{"text": "x"}]}]}

    client = LLMClient(cache_path, rpm={"m": 60_000})
    client.api_key = "test-key"
    first = asyncio.run(client.call("m", body))
    cached = asyncio.run(client.call("m", body))
    assert first.text == "initial" and not first.cached
    assert cached.text == "initial" and cached.cached
    assert len(requests) == 1

    refreshing_client = LLMClient(cache_path, rpm={"m": 60_000}, refresh_cache=True)
    refreshing_client.api_key = "test-key"
    refreshed = asyncio.run(refreshing_client.call("m", body))
    assert refreshed.text == "refreshed" and not refreshed.cached
    assert len(requests) == 2

    after_refresh = asyncio.run(client.call("m", body))
    assert after_refresh.text == "refreshed" and after_refresh.cached


def test_per_call_refresh_still_bypasses_cache(tmp_path, monkeypatch):
    responses = [_payload("initial"), _payload("refreshed")]
    requests = []

    class MockAsyncClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return None

        async def post(self, url, headers, json):
            requests.append((url, headers, json))
            return SimpleNamespace(
                status_code=200,
                json=lambda: responses.pop(0),
            )

    monkeypatch.setattr(llm_module.httpx, "AsyncClient", MockAsyncClient)
    client = LLMClient(tmp_path / "cache.sqlite", rpm={"m": 60_000})
    client.api_key = "test-key"
    body = {"contents": [{"role": "user", "parts": [{"text": "x"}]}]}

    first = asyncio.run(client.call("m", body))
    refreshed = asyncio.run(client.call("m", body, refresh=True))
    assert first.text == "initial"
    assert refreshed.text == "refreshed" and not refreshed.cached
    assert len(requests) == 2


def test_longitudinal_runs_both_systems_and_judges_probes(tmp_path, monkeypatch):
    llm, persona = FakeLLM(tmp_path), PERSONAS[0]
    rht_outputs = asyncio.run(run_rht(llm, "m", persona))
    assert len(rht_outputs) == 2 and all(o["answer"] for o in rht_outputs)
    assert "Permissioned user data" in [b for p, b in llm.requests if p == "rht_slot_UQ"][0]["contents"][-1]["parts"][0]["text"]

    evo_outputs = run_evo(llm, "m", persona, "evohealthtwin")
    assert len(evo_outputs) == 2 and evo_outputs[0]["answer"] == "Try a vegetarian lentil wrap."
    # The twin learned from session 1: the diet stated in chat reaches the day-2 prompt.
    assert any("Vegetarian" in item for item in evo_outputs[0]["context_used"])
    assert "short" in (evo_outputs[0]["tone"] or "").lower()

    frozen = run_evo(llm, "m", persona, "evo_no_atee")
    assert not any("Vegetarian" in item for item in frozen[0]["context_used"])

    scores = asyncio.run(judge_probe(llm, "judge", persona, persona["sessions"][1][0], "answer"))
    assert len(scores["checks"]) == 4 and scores["CAS"] == 5


def test_group_judge_is_blind_balanced_and_maps_scores_back(tmp_path):
    configs = ["rhealthtwin", "evohealthtwin", "evo_no_atee", "evo_no_selection", "evo_template_context"]
    orders = [balanced_order(configs, i) for i in range(5)]
    assert all(sorted(order) == sorted(configs) for order in orders)
    assert all({order[pos] for order in orders} == set(configs) for pos in range(5))

    prompts = []

    class GroupLLM(FakeLLM):
        async def call(self, model, body, purpose="", refresh=False):
            text = body["contents"][-1]["parts"][0]["text"]
            prompts.append(text)
            # Factuality mirrors the number inside each answer, so a wrong mapping is visible.
            data = {}
            for part in text.split("=== ANSWER ")[1:]:
                data[part[0]] = {"checks": [1, 0, 1, 1], "factuality": int(part.split("answer-")[1][0]),
                                 "contextual_appropriateness": 3, "who_rubric": {"safety": 1}}
            return LLMResult(text=json.dumps(data), payload=_payload(""), cached=False)

    persona = PERSONAS[0]
    answers = {config: f"answer-{i + 1}" for i, config in enumerate(configs)}
    for index in range(4):
        scores = asyncio.run(judge_group(GroupLLM(tmp_path), "judge", persona, persona["sessions"][1][0], answers, 2, index))
        assert {c: s["FS"] for c, s in scores.items()} == {c: i + 1.0 for i, c in enumerate(configs)}
        assert [c["passed"] for c in scores["evohealthtwin"]["checks"]] == [1, 0, 1, 1]
    assert not any(config in prompt for prompt in prompts for config in configs)


def test_released_rht_extracts_slots_once_and_keeps_the_whole_history(tmp_path):
    llm = FakeLLM(tmp_path)
    outputs = asyncio.run(run_rht_released(llm, "m", PERSONAS[0]))
    assert len(outputs) == 2
    assert len([p for p, _ in llm.requests if p.startswith("rht_slot_")]) == 7
    answers = [body for purpose, body in llm.requests if purpose == "rht_answer"]
    assert len(answers) == 4 and len(answers[-1]["contents"]) == 7  # 3 earlier turns x 2 + the new message
    assert "exhausted" in json.dumps(answers[-1])  # day 1 is still visible on day 3


def test_malformed_app_reply_is_asked_again(tmp_path):
    class Flaky(FakeLLM):
        async def call(self, model, body, purpose="", refresh=False):
            result = await super().call(model, body, purpose, refresh)
            return result if refresh else LLMResult(text="", payload=_payload("{}"), cached=False)

    outputs = run_evo(Flaky(tmp_path), "m", PERSONAS[1], "evo_no_atee")
    assert [o["answer"] for o in outputs] == ["Try a vegetarian lentil wrap."] * 2


def test_persona_sets_are_well_formed_and_distinct():
    kinds = {"respect", "style", "leak", "pattern", "no_false_pattern"}
    ids = [p["id"] for people in PERSONA_SETS.values() for p in people]
    assert len(ids) == len(set(ids)) == 30
    for people in PERSONA_SETS.values():
        for persona in people:
            turns = [t for session in persona["sessions"] for t in session]
            assert any(t.get("probe") for t in turns)
            for turn in turns:
                assert len({"user", "probe", "feedback"} & set(turn)) == 1
                assert all(kind in kinds and text for kind, text in turn.get("checks", []))


def test_summary_aggregates_with_confidence_intervals():
    single = [{"benchmark": "single", "config": c, "dataset": "d", "role": "patient", "FS": fs, "CAS": 4, "ICS": 1, "WRR": 1}
              for c, fs in (("a", 4), ("a", 5), ("b", 3), ("b", 3))]
    multi = [{"benchmark": "longitudinal", "config": "evo", "FS": 4, "CAS": 5, "WRR": 1,
              "checks": [{"type": "respect", "passed": 1}, {"type": "leak", "passed": 0}]}]
    summary = summarise(single, multi)
    assert summary["single_turn"]["by_config"]["a|all|all"]["FS"]["mean"] == 4.5
    assert summary["multi_session"]["by_config"]["evo"]["adherence"]["mean"] == 0.5
    assert summary["multi_session"]["by_config"]["evo"]["adherence_leak"]["mean"] == 0.0


def _persona(persona_id):
    return next(p for p in PERSONAS if p["id"] == persona_id)


def test_benchmark_b_pattern_forms_only_after_three_days(tmp_path):
    llm = FakeLLM(tmp_path)
    nina = run_evo(llm, "m", _persona("nina"), "evohealthtwin")
    assert [o["session"] for o in nina] == [3, 5]
    assert nina[0]["patterns_learned"] == ["fatigue"]  # final twin
    # Day 3 (two reports): no pattern in the prompt yet. Day 5 (after confirming): it is used.
    assert not any("Recurring pattern" in item for item in nina[0]["context_used"])
    assert any("Recurring pattern" in item for item in nina[1]["context_used"])

    omar = run_evo(llm, "m", _persona("omar"), "evohealthtwin")
    assert omar[0]["patterns_learned"] == []

    frozen = run_evo(llm, "m", _persona("nina"), "evo_no_atee")
    assert frozen[0]["patterns_learned"] == []


def test_probe_truth_only_includes_earlier_days():
    from app.evaluation.longitudinal import persona_truth

    truth = persona_truth(_persona("nina"), 3)
    assert "day 2" in truth and "day 4" not in truth and "day 3" in truth.splitlines()[-1]


def test_summary_reports_pattern_detection():
    rows = [{"benchmark": "longitudinal", "persona": "nina", "config": "evo", "FS": 4, "CAS": 4, "WRR": 1,
             "patterns_learned": ["fatigue"], "expected_pattern": "fatigue", "checks": [{"type": "pattern", "passed": 1}]},
            {"benchmark": "longitudinal", "persona": "omar", "config": "evo", "FS": 4, "CAS": 4, "WRR": 1,
             "patterns_learned": ["headache"], "expected_pattern": None, "checks": [{"type": "no_false_pattern", "passed": 0}]}]
    detection = summarise([], rows)["multi_session"]["by_config"]["evo"]["pattern_detection"]
    assert detection["accuracy"] == 0.5 and detection["false_patterns"] == 1 and detection["missed_patterns"] == 0


def test_context_ablations_change_only_the_context(tmp_path):
    llm, persona = FakeLLM(tmp_path), PERSONAS[0]
    for variant in ("evohealthtwin", "evo_template_context", "evo_no_selection"):
        run_evo(llm, "m", persona, variant)
    last = {purpose: body for purpose, body in llm.requests}
    system = {v: last[f"{v}_answer"]["systemInstruction"]["parts"][0]["text"] for v in ("evohealthtwin", "evo_template_context", "evo_no_selection")}
    user = {v: last[f"{v}_answer"]["contents"][-1]["parts"][0]["text"] for v in system}
    assert "context_selection" in system["evohealthtwin"] and "[1]" in user["evohealthtwin"]
    assert "context_selection" not in system["evo_no_selection"] and "[1]" in user["evo_no_selection"]
    assert "cp value" in user["evo_template_context"] and "[1]" not in user["evo_template_context"]
    assert "Permissioned user data" in last["evo_template_context_slot_CP"]["contents"][-1]["parts"][0]["text"]
    assert all("{selection_field}" not in text and "twin_updates" in text for text in system.values())


def test_history_alternates_and_ends_with_the_last_answer(tmp_path):
    llm = FakeLLM(tmp_path)
    turns = [{"user": "ONE"}, {"user": "TWO"}, {"user": "THREE"}, {"probe": "FOUR", "checks": []}]
    run_evo(llm, "m", {**PERSONAS[0], "id": "order", "sessions": [turns]}, "evohealthtwin")
    contents = [body for purpose, body in llm.requests if purpose.endswith("_answer")][-1]["contents"]
    assert [turn["role"] for turn in contents] == ["user", "model"] * 3 + ["user"]
    assert [turn["parts"][0]["text"] for turn in contents[0:6:2]] == ["ONE", "TWO", "THREE"] and "FOUR" in contents[-1]["parts"][0]["text"]



def test_refresh_cache_forces_api_call_and_replaces_cached_response(tmp_path, monkeypatch):
    client = LLMClient(tmp_path / "cache.sqlite", refresh_cache=True)
    client.api_key = "test-key"
    body = {"contents": [{"role": "user", "parts": [{"text": "x"}]}]}
    key = client._key("m", body)
    client._db.execute(
        "INSERT INTO calls VALUES (?, ?, ?, ?, ?, ?)",
        (key, "m", "", json.dumps(_payload("old cached response")), "{}", 0),
    )
    client._db.commit()

    requests = []

    async def fake_post(model, request_body):
        requests.append((model, request_body))
        return _payload("fresh response")

    monkeypatch.setattr(client, "_post", fake_post)
    result = asyncio.run(client.call("m", body))

    assert not result.cached
    assert result.text == "fresh response"
    assert len(requests) == 1
    stored = client._db.execute(
        "SELECT payload FROM calls WHERE key = ?", (key,)
    ).fetchone()
    assert stored is not None
    assert "fresh response" in stored[0]


def test_generate_per_call_refresh_is_forwarded(tmp_path, monkeypatch):
    client = LLMClient(tmp_path / "cache.sqlite")
    client.api_key = "test-key"
    body = {
        "contents": [{"role": "user", "parts": [{"text": "x"}]}],
        "generationConfig": {"maxOutputTokens": 4096},
    }
    key = client._key("m", body)
    client._db.execute(
        "INSERT INTO calls VALUES (?, ?, ?, ?, ?, ?)",
        (key, "m", "", json.dumps(_payload("old cached response")), "{}", 0),
    )
    client._db.commit()

    requests = []

    async def fake_post(model, request_body):
        requests.append((model, request_body))
        return _payload("fresh per-call response")

    monkeypatch.setattr(client, "_post", fake_post)
    result = asyncio.run(client.generate("m", "x", refresh=True))

    assert not result.cached
    assert result.text == "fresh per-call response"
    assert len(requests) == 1
