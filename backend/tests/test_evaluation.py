import json

from app.scripts.run_evaluation import DATASET_PATH, evaluate


def test_curated_evaluation_reports_measured_metrics_and_unmeasured_claims():
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    report = evaluate(dataset)

    assert report["dataset"]["query_count"] == len(dataset["queries"])
    assert report["dataset"]["memory_count"] == len(dataset["memories"])
    assert set(report["retrieval_comparison"]) == {"basic_llm", "static_context_llm", "evotwin_accm"}
    assert len(report["retrieval_details"]) == len(dataset["queries"])
    assert report["atee_evaluation"]["case_count"] == len(dataset["evolution_cases"])
    assert "live_gemini_response_quality" in report["not_measured"]
    assert "response_latency" in report["not_measured"]
    assert "mongo_chroma_persistence" in report["not_measured"]
