"""Run the context-construction evaluation and save a JSON report.

Usage (from backend/):  python -m app.scripts.run_evaluation
"""
import json
from pathlib import Path

from app.evaluation.context_eval import run

report = run()
path = Path(__file__).resolve().parents[2] / "data" / "evaluation_report.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report["summary"], indent=2))
print(f"Full report: {path}")
