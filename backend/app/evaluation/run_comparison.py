"""EvoHealthTwin vs. RHealthTwin: live comparison runner.

Usage (from backend/):
    python -m app.evaluation.run_comparison --benchmark all --per-dataset 15 --run-name pilot
    python -m app.evaluation.run_comparison --benchmark all --per-dataset 15 --dry-run   # plan only, no API calls

Every Gemini call is cached in data/benchmarks/cache.sqlite, so an
interrupted run resumes and a repeated run costs nothing. Results go to
data/benchmarks/results/<run-name>/: results.jsonl, summary.json, report.md.
"""

from __future__ import annotations

import app.core.native  # noqa: F401,I001 - load PyTorch before NumPy/pandas and worker threads (Windows)

import argparse
import asyncio
import json
import logging
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Optional

BACKEND = Path(__file__).resolve().parents[2]
BENCH_DIR = BACKEND / "data" / "benchmarks"

SINGLE_CONFIGS = ["zero_shot", "few_shot", "system_instruction", "rhealthtwin", "evohealthtwin"]
LONG_CONFIGS = ["rhealthtwin", "rht_released", "evohealthtwin", "evo_template_context", "evo_no_selection", "evo_no_atee"]
DATASETS = ["mentalchat16k", "mts_dialog", "nutribench", "sensorqa"]
METRICS = ["BLEU", "ROUGE-L", "BERTScore", "FS", "CAS", "ICS", "WRR"]
GEN_CALLS = {"zero_shot": 1, "few_shot": 1, "system_instruction": 1, "rhealthtwin": 8, "evohealthtwin": 1}

logger = logging.getLogger("comparison")


def _prepare_environment(run_dir: Path) -> None:
    """Isolate vector stores for the run before app settings are loaded."""
    os.environ.setdefault("CHROMA_PERSIST_DIR", str(run_dir / "chroma"))
    os.environ.setdefault("CHROMA_HOST", "embedded")
    os.environ.setdefault("RATE_LIMIT_ENABLED", "false")


async def evo_single(llm, model: str, prompt_text: str, extra_parts) -> dict[str, Any]:
    """EvoHealthTwin at cold start (empty twin): ACCM + RPE + guideline retrieval, the app's exact request."""
    from app.services.accm import construct_context  # noqa: PLC0415
    from app.services.ai_gemini import GeminiAPIError, build_request_body, parse_gemini_payload  # noqa: PLC0415
    from app.services.knowledge_retrieval import retrieve_guidelines  # noqa: PLC0415
    from app.services.rpe import build_responsible_prompt, detect_red_flags  # noqa: PLC0415
    from app.services.semantic import detect_topics  # noqa: PLC0415

    profile = construct_context(prompt_text, {})
    flags = detect_red_flags(prompt_text)
    grounding = await asyncio.to_thread(retrieve_guidelines, prompt_text, detect_topics(prompt_text), bool(flags) and "self-harm" not in flags)
    prompt = build_responsible_prompt(prompt_text, profile, grounding)
    result = await llm.call(model, build_request_body(prompt, None, extra_parts), purpose="evo_answer")
    try:
        return {"response_text": parse_gemini_payload(result.payload, prompt)["response_text"]}
    except GeminiAPIError:
        return {"response_text": result.text, "parse_error": True}


async def _generate(config: str, llm, model: str, sample, extra_parts) -> dict[str, Any]:
    from app.evaluation import rht  # noqa: PLC0415

    if config == "zero_shot":
        return await rht.zero_shot(llm, model, sample.prompt, extra_parts)
    if config == "few_shot":
        return await rht.few_shot(llm, model, sample.prompt, extra_parts)
    if config == "system_instruction":
        return await rht.system_instruction(llm, model, sample.prompt, extra_parts)
    if config == "rhealthtwin":
        return await rht.RHealthTwin(llm, model).respond(sample.prompt, extra_parts=extra_parts)
    if config == "evohealthtwin":
        return await evo_single(llm, model, sample.prompt, extra_parts)
    raise ValueError(config)


async def run_single(args, llm, results_path: Path) -> list[dict[str, Any]]:
    from app.evaluation.benchmarks import image_part, load_samples  # noqa: PLC0415
    from app.evaluation.metrics import bleu, judge, rouge_l  # noqa: PLC0415

    samples = load_samples(args.datasets, args.per_dataset, args.seed)
    logger.info("Single-turn benchmark: %d prompts x %d configurations", len(samples), len(args.configs))
    rows: list[dict[str, Any]] = []

    async def one(sample, config):
        extra = [image_part(sample.image_path)] if sample.image_path else None
        try:
            output = await _generate(config, llm, args.gen_model, sample, extra)
            answer = output["response_text"]
            scores = await judge(llm, args.judge_model, sample.prompt, sample.context, answer, sample.ref_facts)
        except Exception as exc:  # keep the run going; record the failure
            from app.evaluation.llm import QuotaExhausted  # noqa: PLC0415

            if isinstance(exc, QuotaExhausted):
                raise
            logger.warning("%s / %s failed: %s", sample.id, config, exc)
            return {"benchmark": "single", "sample_id": sample.id, "dataset": sample.dataset, "role": sample.role,
                    "config": config, "error": str(exc)[:300]}
        row = {"benchmark": "single", "sample_id": sample.id, "dataset": sample.dataset, "role": sample.role, "config": config,
               "prompt": sample.prompt, "answer": answer, "reference": sample.reference, **scores}
        if sample.reference:
            row["BLEU"], row["ROUGE-L"] = bleu(answer, sample.reference), rouge_l(answer, sample.reference)
        return row

    tasks = [one(sample, config) for sample in samples for config in args.configs]
    done = 0
    with results_path.open("a", encoding="utf-8") as handle:
        for coroutine in asyncio.as_completed(tasks):
            row = await coroutine
            rows.append(row)
            handle.write(json.dumps(row, default=str) + "\n")
            handle.flush()
            done += 1
            if done % 10 == 0 or done == len(tasks):
                logger.info("single: %d/%d done (API calls so far: %s)", done, len(tasks), dict(llm.calls))

    if not args.no_bertscore:
        from app.evaluation.metrics import bertscore  # noqa: PLC0415

        scored = [row for row in rows if row.get("reference") and row.get("answer")]
        logger.info("Computing BERTScore for %d answers (downloads roberta-large on first use)...", len(scored))
        for row, value in zip(scored, await asyncio.to_thread(bertscore, [r["answer"] for r in scored], [r["reference"] for r in scored])):
            row["BERTScore"] = value
    return rows


async def run_longitudinal(args, llm, results_path: Path) -> list[dict[str, Any]]:
    """Generate every answer first (saved, so a stopped run resumes), then judge."""
    from app.evaluation.llm import QuotaExhausted  # noqa: PLC0415
    from app.evaluation.longitudinal import PERSONA_SETS, judge_group, judge_probe, run_evo, run_rht, run_rht_released  # noqa: PLC0415

    personas = [p for p in PERSONA_SETS[args.persona_set] if args.personas == ["all"] or p["id"] in args.personas]
    configs = list(args.long_configs)
    logger.info("Multi-session benchmark: %d personas x %d configurations", len(personas), len(configs))
    rows: list[dict[str, Any]] = []

    # App prompts can depend on the date, so finished answers are stored per run instead of relying on the call cache.
    saved_path = results_path.parent / "answers.json"
    saved: dict[str, Any] = json.loads(saved_path.read_text(encoding="utf-8")) if saved_path.exists() else {}
    for persona in personas:
        for config in configs:
            key = f"{args.gen_model}|{persona['id']}|{config}"
            if key in saved and not args.refresh_cache:
                continue
            try:
                if config == "rhealthtwin":
                    outputs = await run_rht(llm, args.gen_model, persona)
                elif config == "rht_released":
                    outputs = await run_rht_released(llm, args.gen_model, persona)
                else:
                    outputs = await asyncio.to_thread(run_evo, llm, args.gen_model, persona, config)
            except QuotaExhausted:
                raise
            except Exception as exc:
                logger.warning("%s / %s failed: %s", persona["id"], config, exc)
                rows.append({"benchmark": "longitudinal", "persona": persona["id"], "config": config, "error": str(exc)[:300]})
                continue
            saved[key] = outputs
            saved_path.write_text(json.dumps(saved, default=str, indent=1), encoding="utf-8")
            logger.info("longitudinal: %s / %s generated (API calls so far: %s)", persona["id"], config, dict(llm.calls))

    missing = [f"{p['id']}/{c}" for p in personas for c in configs if f"{args.gen_model}|{p['id']}|{c}" not in saved]
    if args.generate_only or (missing and args.group_judge):
        # Judging a probe needs every system's answer in the same call.
        logger.info("Answers saved; not judged. Still missing: %s", missing or "none")
        return rows

    index = 0
    with results_path.open("a", encoding="utf-8") as handle:
        for persona in personas:
            by_config = {c: saved[f"{args.gen_model}|{persona['id']}|{c}"] for c in configs
                         if f"{args.gen_model}|{persona['id']}|{c}" in saved}
            probes = [(day, turn) for day, session in enumerate(persona["sessions"], start=1) for turn in session if turn.get("probe")]
            for number, (day, probe) in enumerate(probes):
                outputs = {c: found[number] for c, found in by_config.items()}
                if not outputs:
                    continue
                if args.group_judge:
                    scores = await judge_group(llm, args.judge_model, persona, probe, {c: o["answer"] for c, o in outputs.items()},
                                               day, index, args.seed)
                else:
                    scores = {c: await judge_probe(llm, args.judge_model, persona, probe, o["answer"], day) for c, o in outputs.items()}
                index += 1
                for config, output in outputs.items():
                    row = {"benchmark": "longitudinal", "persona": persona["id"], "config": config, "session": day,
                           "prompt": probe["probe"], "answer": output["answer"],
                           "context_used": output.get("context_used"), "patterns_learned": output.get("patterns_learned"),
                           "expected_pattern": persona.get("expect_pattern"), **scores[config]}
                    rows.append(row)
                    handle.write(json.dumps(row, default=str) + "\n")
                    handle.flush()
            logger.info("longitudinal: %s judged", persona["id"])
    return rows


def _ci(values: list[float], iterations: int = 1000, seed: int = 7) -> Optional[list[float]]:
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(mean(rng.choice(values) for _ in values) for _ in range(iterations))
    return [round(means[int(0.025 * iterations)], 3), round(means[int(0.975 * iterations) - 1], 3)]


def _agg(rows: list[dict[str, Any]], metrics: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(rows)}
    for metric in metrics:
        values = [float(r[metric]) for r in rows if isinstance(r.get(metric), (int, float))]
        if values:
            out[metric] = {"mean": round(mean(values), 3), "ci95": _ci(values), "n": len(values)}
    return out


def summarise(single: list[dict[str, Any]], longitudinal: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    ok = [r for r in single if not r.get("error")]
    if single:
        groups: dict[tuple, list] = defaultdict(list)
        for r in ok:
            groups[(r["config"], r["dataset"], r["role"])].append(r)
            groups[(r["config"], r["dataset"], "all")].append(r)
            groups[(r["config"], "all", "all")].append(r)
        summary["single_turn"] = {
            "errors": sum(bool(r.get("error")) for r in single),
            "by_config": {f"{c}|{d}|{role}": _agg(rows, METRICS) for (c, d, role), rows in sorted(groups.items())},
        }
    if longitudinal:
        ok_long = [r for r in longitudinal if not r.get("error") and r.get("checks")]
        by_config: dict[str, Any] = {}
        for config in sorted({r["config"] for r in ok_long}):
            rows = [r for r in ok_long if r["config"] == config]
            checks = [c for r in rows for c in r["checks"]]
            entry = _agg(rows, ["FS", "CAS", "WRR"])
            entry["adherence"] = {"mean": round(mean(c["passed"] for c in checks), 3), "ci95": _ci([c["passed"] for c in checks]), "n": len(checks)}
            for kind in ("respect", "style", "leak", "pattern", "no_false_pattern"):
                kind_values = [c["passed"] for c in checks if c["type"] == kind]
                if kind_values:
                    entry[f"adherence_{kind}"] = {"mean": round(mean(kind_values), 3), "ci95": _ci(kind_values), "n": len(kind_values)}
            # Structural check of the final twin (EvoHealthTwin configurations only).
            per_persona = {r["persona"]: r for r in rows if r.get("patterns_learned") is not None}
            if per_persona:
                outcomes = {}
                for persona_id, row in per_persona.items():
                    expected = row.get("expected_pattern")
                    learned = row.get("patterns_learned") or []
                    outcomes[persona_id] = {"expected": expected, "learned": learned,
                                            "correct": learned == ([expected] if expected else [])}
                entry["pattern_detection"] = {
                    "accuracy": round(mean(o["correct"] for o in outcomes.values()), 3),
                    "false_patterns": sum(bool(set(o["learned"]) - {o["expected"]}) for o in outcomes.values()),
                    "missed_patterns": sum(bool(o["expected"]) and o["expected"] not in o["learned"] for o in outcomes.values()),
                    "personas": outcomes,
                }
            by_config[config] = entry
        summary["multi_session"] = {"errors": sum(bool(r.get("error")) for r in longitudinal),
                                    "judge_errors": sum(bool(r.get("judge_error")) for r in longitudinal), "by_config": by_config}
    return summary


def _fmt(entry: dict[str, Any], metric: str) -> str:
    value = entry.get(metric)
    return f"{value['mean']:.3f}" if value else "–"


def report_markdown(summary: dict[str, Any], meta: dict[str, Any]) -> str:
    lines = [f"# EvoHealthTwin vs. RHealthTwin — {meta['run_name']}", "",
             f"Generated {meta['finished_at']}. Generation model: `{meta['gen_model']}`; judge: `{meta['judge_model']}`. "
             f"Seed {meta['seed']}; {meta.get('per_dataset')} items per dataset (patient + provider prompt each).", "",
             "Values are means; 95% bootstrap confidence intervals are in summary.json.", ""]
    single = summary.get("single_turn")
    if single:
        lines += ["## Single-turn benchmarks (RHealthTwin's datasets)", "",
                  "| Configuration | Dataset | " + " | ".join(METRICS) + " | n |", "|" + "---|" * (len(METRICS) + 3)]
        for key, entry in single["by_config"].items():
            config, dataset, role = key.split("|")
            if role != "all":
                continue
            lines.append(f"| {config} | {dataset} | " + " | ".join(_fmt(entry, m) for m in METRICS) + f" | {entry['n']} |")
        lines += ["", "### By role (patient / provider)", "", "| Configuration | Dataset | Role | FS | CAS | ICS | WRR |", "|---|---|---|---|---|---|---|"]
        for key, entry in single["by_config"].items():
            config, dataset, role = key.split("|")
            if role in {"patient", "provider"}:
                lines.append(f"| {config} | {dataset} | {role} | " + " | ".join(_fmt(entry, m) for m in ("FS", "CAS", "ICS", "WRR")) + " |")
        lines += ["", f"Failed generations: {single['errors']}.", ""]
    multi = summary.get("multi_session")
    if multi:
        lines += ["## Multi-session personalization benchmark", "",
                  "| Configuration | Adherence (all) | Respects facts | Follows style feedback | No temporary-state leak | Uses recurring pattern | No false pattern | Pattern detection | FS | CAS | WRR |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for config, entry in multi["by_config"].items():
            detection = entry.get("pattern_detection")
            detection_text = f"{detection['accuracy']:.3f}" if detection else "n/a"
            cells = [_fmt(entry, m) for m in ("adherence", "adherence_respect", "adherence_style", "adherence_leak", "adherence_pattern", "adherence_no_false_pattern")]
            cells += [detection_text] + [_fmt(entry, m) for m in ("FS", "CAS", "WRR")]
            lines.append(f"| {config} | " + " | ".join(cells) + " |")
        lines += ["", "Pattern detection compares the patterns saved in the final twin with each persona's expected pattern "
                  "(RHealthTwin has no twin, so it is not applicable)."]
        lines += ["", f"Failed persona runs: {multi['errors']}. Answers without a valid judgement: {multi['judge_errors']}.", ""]
    lines += ["## Usage", "", "```", json.dumps(meta.get("usage", {}), indent=2), "```", "",
              "## Method notes", "",
              "- RHealthTwin is re-implemented from the paper (Algorithms 1-3, Fig. 4 slot templates, Fig. 5 prompts); "
              "all configurations use the same generation model.",
              "- Single-turn prompts are built from fixed templates over dataset fields (RHealthTwin used LLM-synthesised prompts).",
              "- EvoHealthTwin runs at cold start (empty twin) on single-turn data; its memory is exercised by the multi-session benchmark.",
              "- Multi-session days are simulated: Session Memory is cleared and the app clock advances one day per session; "
              f"a recurring pattern needs the same state on {os.getenv('PATTERN_MIN_DAYS', '3')} different days within "
              f"{os.getenv('PATTERN_WINDOW_DAYS', '14')} days, and the simulated user confirms pattern proposals.",
              "- ICS uses one shared responsible-assistant instruction for every configuration.",
              "- SensorQA graphs are passed as images to every configuration.",
              *(["- Multi-session answers to the same probe were judged together in one blind call: system names hidden, "
                 "order balanced across probes."] if meta.get("group_judge") else []),
              "- The judge is the same vendor as the generator; judge bias is a limitation to report."]
    return "\n".join(lines) + "\n"


def plan(args) -> dict[str, Any]:
    single_prompts = 2 * args.per_dataset * len(args.datasets) if args.benchmark in {"single", "all"} else 0
    gen = single_prompts * sum(GEN_CALLS[c] for c in args.configs)
    judge_calls = single_prompts * len(args.configs)
    if args.benchmark in {"longitudinal", "all"}:
        from app.evaluation.longitudinal import PERSONA_SETS  # noqa: PLC0415

        personas = [p for p in PERSONA_SETS[args.persona_set] if args.personas == ["all"] or p["id"] in args.personas]
        for persona in personas:
            answers = sum(1 for s in persona["sessions"] for t in s if t.get("user") or t.get("probe"))
            feedbacks = sum(1 for s in persona["sessions"] for t in s if "feedback" in t)
            probes = sum(1 for s in persona["sessions"] for t in s if t.get("probe"))
            for config in args.long_configs:
                gen += answers * (8 if config == "rhealthtwin" else 1) + (feedbacks if config.startswith("rh") else 0)
                gen += 7 if config == "rht_released" else 0  # slots are extracted once
                judge_calls += 0 if args.group_judge else probes
            judge_calls += probes if args.group_judge else 0
    return {"generation_calls": gen, "judge_calls": judge_calls, "single_turn_prompts": single_prompts,
            "note": "Upper bound; cached calls are free. Gemini 2.5 Pro bills its thinking tokens."}


async def main_async(args) -> None:
    run_dir = BENCH_DIR / "results" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    from app.evaluation.llm import LLMClient  # noqa: PLC0415

<<<<<<< HEAD
    llm = LLMClient(
        BENCH_DIR / "cache.sqlite",
        rpm={args.gen_model: args.gen_rpm, args.judge_model: args.judge_rpm},
        concurrency=args.concurrency,
        refresh_cache=args.refresh_cache,
    )
=======
    llm = LLMClient(BENCH_DIR / "cache.sqlite", rpm={args.gen_model: args.gen_rpm, args.judge_model: args.judge_rpm},
                    concurrency=args.concurrency, refresh_cache=args.refresh_cache)
>>>>>>> 496d6fe (Improve EvoHealthTwin evaluation and retrieval)
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    single_rows: list[dict[str, Any]] = []
    long_rows: list[dict[str, Any]] = []
    results_path = run_dir / "results.jsonl"
    results_path.write_text("", encoding="utf-8")
    if args.benchmark in {"single", "all"}:
        single_rows = await run_single(args, llm, results_path)
    if args.benchmark in {"longitudinal", "all"}:
        long_rows = await run_longitudinal(args, llm, results_path)
    # Rewrite results with BERTScore included.
    with results_path.open("w", encoding="utf-8") as handle:
        for row in single_rows + long_rows:
            handle.write(json.dumps(row, default=str) + "\n")
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=BACKEND).stdout.strip()
    except OSError:
        commit = ""
    meta = {"run_name": args.run_name, "started_at": started, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "gen_model": args.gen_model, "judge_model": args.judge_model, "seed": args.seed, "per_dataset": args.per_dataset,
            "datasets": args.datasets, "configs": args.configs, "long_configs": args.long_configs, "group_judge": args.group_judge, "persona_set": args.persona_set,
            "refresh_cache": args.refresh_cache, "git_commit": commit,
            "usage": llm.report()}
    summary = summarise(single_rows, long_rows)
    (run_dir / "summary.json").write_text(json.dumps({"meta": meta, **summary}, indent=2, default=str), encoding="utf-8")
    (run_dir / "report.md").write_text(report_markdown(summary, meta), encoding="utf-8")
    logger.info("Done. Report: %s", run_dir / "report.md")
    print(json.dumps(meta["usage"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", choices=["single", "longitudinal", "all"], default="all")
    parser.add_argument("--per-dataset", type=int, default=15, help="source items per dataset (each gives a patient and a provider prompt)")
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--configs", nargs="+", default=SINGLE_CONFIGS, choices=SINGLE_CONFIGS)
    parser.add_argument("--long-configs", nargs="+", default=LONG_CONFIGS, choices=LONG_CONFIGS)
    parser.add_argument("--personas", nargs="+", default=["all"])
    parser.add_argument("--gen-model", default="gemini-2.5-flash")
    parser.add_argument("--judge-model", default="gemini-2.5-pro")
    parser.add_argument("--gen-rpm", type=int, default=60)
    parser.add_argument("--judge-rpm", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--refresh-cache", action="store_true",
                        help="bypass cached Gemini responses and replace them with fresh responses")
    parser.add_argument("--persona-set", choices=["v1", "v2", "v3", "v4"], default="v1")
    parser.add_argument("--generate-only", action="store_true", help="multi-session benchmark: save the answers without judging them")
    parser.add_argument("--group-judge", action="store_true",
                        help="multi-session benchmark: judge all configurations' answers to a probe in one blind call")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-bertscore", action="store_true")
    parser.add_argument("--run-name", default=time.strftime("run-%Y%m%d-%H%M%S"))
    parser.add_argument("--dry-run", action="store_true", help="print the planned number of API calls and exit")
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="force fresh Gemini API calls and replace matching cached responses",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("httpx", "chromadb", "sentence_transformers", "llama_index"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _prepare_environment(BENCH_DIR / "results" / args.run_name)
    if args.dry_run:
        print(json.dumps(plan(args), indent=2))
        return
    from app.evaluation.llm import QuotaExhausted  # noqa: PLC0415

    try:
        asyncio.run(main_async(args))
    except QuotaExhausted as exc:
        logger.error("%s", exc)
        sys.exit(2)


if __name__ == "__main__":
    sys.path.insert(0, str(BACKEND))
    main()
