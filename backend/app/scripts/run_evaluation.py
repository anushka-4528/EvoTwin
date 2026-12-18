import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.services.atee import classify_feedback
from app.services.context_builder import (
    discover_context,
    rank_context,
    structure_context,
    validate_context,
)


APP_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = APP_ROOT / "evaluation" / "retrieval_dataset.json"
DEFAULT_OUTPUT_PATH = BACKEND_ROOT / "data" / "evaluation_report.json"


def _retrieved_ids(query: str, memories: list[dict[str, Any]], limit: int) -> list[str]:
    long_term = [item for item in memories if item["memory_type"] == "long_term"]
    session = [item for item in memories if item["memory_type"] == "session"]
    candidates = discover_context(query, {}, None, long_term, session, (), ())
    validated = validate_context(candidates, query)
    ranked = rank_context(validated, query)
    structured = structure_context(ranked)
    return [item["memory_id"] for item in structured if item["memory_id"]][:limit]


def _metrics(
    queries: list[dict[str, Any]],
    retrieved_by_query: dict[str, list[str]],
    limit: int,
) -> dict[str, float]:
    precisions: list[float] = []
    recalls: list[float] = []
    for query in queries:
        relevant = set(query["relevant_memory_ids"])
        retrieved = retrieved_by_query[query["id"]][:limit]
        hits = len(relevant.intersection(retrieved))
        precisions.append(hits / limit)
        recalls.append(hits / len(relevant) if relevant else 0.0)
    return {
        f"precision_at_{limit}": round(sum(precisions) / len(precisions), 4) if precisions else 0.0,
        f"recall_at_{limit}": round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
    }


def _layer_for(classification: dict[str, Any]) -> str:
    if classification.get("pending_change"):
        return "confirmation_required"
    if classification.get("clarification_required"):
        return "clarification"
    return classification.get("memory_type") or "none"


def evaluate(dataset: dict[str, Any]) -> dict[str, Any]:
    memories = dataset["memories"]
    queries = dataset["queries"]
    limit = int(dataset["k"])
    active_memory_ids = [item["id"] for item in memories if item.get("active", True)]

    basic = {item["id"]: [] for item in queries}
    static = {item["id"]: active_memory_ids for item in queries}
    adaptive = {
        item["id"]: _retrieved_ids(item["query"], memories, limit)
        for item in queries
    }

    evolution_results = []
    for case in dataset["evolution_cases"]:
        actual = classify_feedback(case["text"])
        actual_layer = _layer_for(actual)
        evolution_results.append({
            "text": case["text"],
            "expected_class": case["expected_class"],
            "actual_class": actual["classification"],
            "expected_layer": case["expected_layer"],
            "actual_layer": actual_layer,
            "class_correct": actual["classification"] == case["expected_class"],
            "layer_correct": actual_layer == case["expected_layer"],
        })

    case_count = len(evolution_results)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": dataset["name"],
            "version": dataset["version"],
            "description": dataset["description"],
            "query_count": len(queries),
            "memory_count": len(memories),
            "k": limit,
        },
        "methodology": {
            "basic_llm": "No Digital Twin memories are retrieved.",
            "static_context_llm": "The same active memory list is supplied for every query without adaptive selection.",
            "evotwin": "The repository ACCM discovery, validation, ranking and structuring functions are run on the same query set.",
            "metric_denominator": f"Precision@{limit} uses K as the denominator, including when fewer than K items are returned.",
            "no_model_claim": "This local benchmark evaluates retrieval and classification only; it does not call Gemini or score generated answers.",
        },
        "retrieval_comparison": {
            "basic_llm": _metrics(queries, basic, limit),
            "static_context_llm": _metrics(queries, static, limit),
            "evotwin_accm": _metrics(queries, adaptive, limit),
        },
        "retrieval_details": [
            {
                "query_id": item["id"],
                "query": item["query"],
                "relevant_memory_ids": item["relevant_memory_ids"],
                "retrieved_memory_ids": adaptive[item["id"]],
            }
            for item in queries
        ],
        "atee_evaluation": {
            "case_count": case_count,
            "classification_accuracy": round(
                sum(item["class_correct"] for item in evolution_results) / case_count, 4,
            ) if case_count else 0.0,
            "memory_layer_accuracy": round(
                sum(item["layer_correct"] for item in evolution_results) / case_count, 4,
            ) if case_count else 0.0,
            "cases": evolution_results,
        },
        "not_measured": {
            "live_gemini_response_quality": "Requires a live Gemini run and independent human ratings; not inferred from retrieval metrics.",
            "response_latency": "Not measured; the benchmark does not make model or database network calls.",
            "mongo_chroma_persistence": "Requires live MongoDB and ChromaDB services; not tested by this local fixture.",
        },
        "limitations": [
            "The dataset is small and curated; results do not establish clinical quality or generalization.",
            "The basic and static baselines are retrieval-context configurations, not separately generated LLM responses.",
            "EvoTwin metrics evaluate the current deterministic ACCM and ATEE classifiers, not user outcomes.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the reproducible local ACCM/ATEE benchmark.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    report = evaluate(dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
