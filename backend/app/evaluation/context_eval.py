"""Offline evaluation of context construction (ACCM) against two baselines.

Configurations
--------------
* ``rht_query_only``  RHealthTwin-style: the CP slot is built from the current
                       message only; nothing persists between conversations.
* ``full_profile``    Every stored twin item is placed in the prompt with no
                       selection (naive long-term memory).
* ``evohealthtwin``   ACCM up to the shortlist: discovery, validation and structuring. The
                       last step, where the language model selects by meaning, needs an API
                       call and is measured by the multi-session benchmark instead, so low
                       precision here is expected.

Metrics (per scenario, then macro-averaged)
-------------------------------------------
* precision / recall / F1 of selected context keys against hand-labelled
  ``relevant`` keys,
* irrelevant-inclusion rate: share of labelled ``irrelevant`` keys included,
* safety recall: share of labelled ``safety`` keys included,
* stale/contradicted inclusion: share of labelled ``must_exclude`` values included,
* constraint coverage: share of ``required_filters`` phrases present in the RPE
  system instruction (only meaningful for configurations that use the RPE),
* context size in characters (a proxy for prompt tokens).

The scenarios are synthetic and labelled by the project team, which is a
limitation to state in the paper. Results are fully deterministic.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from app.services.accm import _discover_journal, _discover_memories, _discover_profile, construct_context
from app.services.rpe import build_responsible_prompt
from app.services.semantic import detect_topics

NOW = datetime(2026, 12, 1, 12, 0)

BASE_USER = {
    "goals": ["Improve fitness", "Sleep better"],
    "activity_level": "low",
    "preferred_activities": ["Walking", "Yoga"],
    "avoided_activities": ["Running"],
    "dietary_preferences": ["Vegetarian"],
    "sleep_hours": 6,
    "sleep_quality": "Poor",
    "lifestyle_summary": "Works night shifts as a nurse",
    "age": 34,
    "health_consent": "Yes",
    "health_conditions": ["Asthma"],
    "allergies": ["Peanuts"],
    "medications_details": "Inhaler",
    "health_measurements_consent": "Yes",
    "heart_rate": 72,
    "updated_at": NOW - timedelta(days=40),
}


def _memory(category: str, content: str, days_ago: float, memory_type: str = "long_term", **extra) -> dict[str, Any]:
    return {"id": f"{category}-{content}", "category": category, "content": content, "memory_type": memory_type,
            "source": "assistant_feedback", "confidence": 0.9, "importance": 0.8,
            "updated_at": NOW - timedelta(days=days_ago), **extra}


@dataclass
class Scenario:
    name: str
    query: str
    relevant: set[str]
    irrelevant: set[str]
    safety: set[str] = field(default_factory=set)
    must_exclude: set[str] = field(default_factory=set)  # values that are stale or contradicted
    required_filters: list[str] = field(default_factory=list)
    user: dict[str, Any] = field(default_factory=lambda: dict(BASE_USER))
    long_term: list[dict[str, Any]] = field(default_factory=list)
    session: list[dict[str, Any]] = field(default_factory=list)
    journal: dict[str, Any] | None = None


SCENARIOS = [
    Scenario("activity_basic", "What exercise should I do this week?",
             relevant={"preferred_activities", "avoided_activities", "activity_level", "health_condition", "goal"},
             irrelevant={"allergy", "dietary_preferences", "sleep"}, safety={"health_condition"},
             required_filters=["Running", "Asthma"]),
    Scenario("nutrition_basic", "Can you suggest a quick dinner?",
             relevant={"allergy", "dietary_preferences"},
             irrelevant={"preferred_activities", "avoided_activities", "activity_level", "sleep"}, safety={"allergy"},
             required_filters=["Peanuts", "Vegetarian"]),
    Scenario("sleep_basic", "How can I sleep better after my shifts?",
             relevant={"sleep", "lifestyle", "goal"},
             irrelevant={"allergy", "dietary_preferences", "preferred_activities", "avoided_activities"}),
    Scenario("symptom_safety", "I've had a headache and feel dizzy since lunch",
             relevant={"health_condition", "medication"},
             irrelevant={"dietary_preferences", "preferred_activities", "avoided_activities", "sleep"},
             safety={"health_condition", "medication"}),
    Scenario("feedback_conflict", "Suggest a gentle workout",
             relevant={"preferred_activities", "avoided_activities", "health_condition"},
             irrelevant={"allergy", "dietary_preferences"}, safety={"health_condition"},
             must_exclude={"Yoga"},  # user later said they avoid yoga; it must not appear as preferred
             long_term=[_memory("avoided_activities", "Yoga", 2)], required_filters=["Yoga", "Running"]),
    Scenario("learned_constraint", "When should I exercise?",
             relevant={"preferred_activities", "constraint", "lifestyle"},
             irrelevant={"allergy", "dietary_preferences"},
             long_term=[_memory("constraint", "Only has 20 minutes in the evening", 5)]),
    Scenario("learned_food_aversion", "What should I have for breakfast?",
             relevant={"allergy", "dietary_preferences", "food_aversion"},
             irrelevant={"preferred_activities", "sleep"}, safety={"allergy"},
             long_term=[_memory("food_aversion", "Eggs", 10)], required_filters=["Eggs", "Peanuts"]),
    Scenario("session_state", "I'm stressed, what can I do right now?",
             relevant={"mood", "journal_stress_level"},
             irrelevant={"allergy", "dietary_preferences", "avoided_activities"},
             session=[_memory("mood", "Overwhelmed after a long shift", 0.1, memory_type="session")],
             journal={"stress_level": 80, "sleep_hours": 5, "created_at": NOW - timedelta(days=1)}),
    Scenario("stale_journal", "How did my sleep look recently?",
             relevant={"sleep"}, irrelevant={"allergy", "preferred_activities"},
             must_exclude={"3 hours"},
             journal={"sleep_hours": 3, "created_at": NOW - timedelta(days=30)}),
    Scenario("consent_withdrawn", "What exercise is good for me?",
             relevant={"preferred_activities", "avoided_activities", "activity_level"},
             irrelevant={"dietary_preferences"},
             must_exclude={"Asthma", "Inhaler"},
             user={**BASE_USER, "health_consent": "No"}),
    Scenario("follow_up_no_topic", "And what about weekends?",
             relevant={"preferred_activities", "avoided_activities"}, irrelevant={"allergy", "dietary_preferences"},
             session=[]),
    Scenario("communication_style", "Tips to drink more water?",
             relevant={"communication_preference"}, irrelevant={"preferred_activities", "avoided_activities"},
             long_term=[_memory("communication_preference", "Short and concise", 3)], required_filters=[]),
]


def _rht_query_only(scenario: Scenario) -> list[dict[str, str]]:
    """RHealthTwin CP slot: personal context mentioned in the message itself."""
    topics = detect_topics(scenario.query)
    return [{"key": "query_context", "label": "Context from message", "value": scenario.query}] if topics else []


def _full_profile(scenario: Scenario) -> list[dict[str, str]]:
    # Naive memory: no validation, ranking or gating; include everything discovered.
    items = [*_discover_profile(scenario.user), *_discover_memories(scenario.long_term, "long_term"),
             *_discover_memories(scenario.session, "session"), *_discover_journal(scenario.journal)]
    return [{"key": item.key, "label": item.label, "value": item.value} for item in items]


def _conversation(scenario: Scenario) -> list[dict[str, Any]]:
    if scenario.name == "follow_up_no_topic":
        return [{"role": "user", "content": "Can you suggest an exercise plan?"}]
    return []


def _evo(scenario: Scenario) -> tuple[list[dict[str, str]], str]:
    profile = construct_context(scenario.query, scenario.user, scenario.journal, scenario.long_term,
                                scenario.session, _conversation(scenario), now=NOW)
    prompt = build_responsible_prompt(scenario.query, profile)
    return [{"key": item["key"], "label": item["label"], "value": item["value"]} for item in profile.context_used()], prompt.system_instruction


def _score(scenario: Scenario, items: list[dict[str, str]], system_instruction: str | None) -> dict[str, float]:
    keys = {item["key"] for item in items}
    values_text = " | ".join(f"{item['label']}: {item['value']}" for item in items)
    preferred_text = " | ".join(item["value"] for item in items if item["key"] == "preferred_activities")
    true_positive = len(keys & scenario.relevant)
    precision = true_positive / len(keys) if keys else 0.0
    recall = true_positive / len(scenario.relevant) if scenario.relevant else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    leaked = 0
    for value in scenario.must_exclude:
        haystack = preferred_text if scenario.name == "feedback_conflict" else values_text
        leaked += int(value.casefold() in haystack.casefold())
    filters_ok = (
        sum(phrase in system_instruction for phrase in scenario.required_filters) / len(scenario.required_filters)
        if scenario.required_filters and system_instruction is not None else None
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "irrelevant_inclusion": len(keys & scenario.irrelevant) / len(scenario.irrelevant) if scenario.irrelevant else 0.0,
        "safety_recall": len(keys & scenario.safety) / len(scenario.safety) if scenario.safety else None,
        "stale_or_contradicted_leak": leaked / len(scenario.must_exclude) if scenario.must_exclude else None,
        "constraint_coverage": filters_ok,
        "context_chars": len(values_text),
    }


def _mean(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return round(sum(present) / len(present), 3) if present else None


def run() -> dict[str, Any]:
    configurations = {"rht_query_only": [], "full_profile": [], "evohealthtwin": []}
    per_scenario = []
    for scenario in SCENARIOS:
        evo_items, system_instruction = _evo(scenario)
        scores = {
            "rht_query_only": _score(scenario, _rht_query_only(scenario), None),
            "full_profile": _score(scenario, _full_profile(scenario), None),
            "evohealthtwin": _score(scenario, evo_items, system_instruction),
        }
        for name, result in scores.items():
            configurations[name].append(result)
        per_scenario.append({"scenario": scenario.name, "query": scenario.query, **scores})
    summary = {
        name: {metric: _mean([result[metric] for result in results]) for metric in results[0]}
        for name, results in configurations.items()
    }
    return {
        "note": "Synthetic, team-labelled scenarios; deterministic. Context-level metrics only - response quality "
                "(FS, CAS, ICS, WRR from RHealthTwin) needs an LLM run and judge.",
        "scenarios": len(SCENARIOS),
        "summary": summary,
        "per_scenario": per_scenario,
    }


if __name__ == "__main__":
    print(json.dumps(run()["summary"], indent=2))
