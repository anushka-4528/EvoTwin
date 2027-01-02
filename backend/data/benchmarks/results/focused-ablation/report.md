# EvoHealthTwin vs. RHealthTwin — focused-ablation

Generated 2027-01-02 14:23:51. Generation model: `gemini-3.5-flash-lite`; judge: `gemini-3.5-flash-lite`. Seed 42; 15 items per dataset (patient + provider prompt each).

Values are means; 95% bootstrap confidence intervals are in summary.json.

## Multi-session personalization benchmark

| Configuration | Adherence (all) | Respects facts | Follows style feedback | No temporary-state leak | Uses recurring pattern | No false pattern | Pattern detection | FS | CAS | WRR |
|---|---|---|---|---|---|---|---|---|---|---|
| evo_no_atee | 0.583 | 0.333 | 0.750 | 1.000 | – | – | 1.000 | 5.000 | 3.000 | 1.000 |
| evohealthtwin | 1.000 | 1.000 | 1.000 | 1.000 | – | – | 1.000 | 5.000 | 4.750 | 1.000 |
| rhealthtwin | 0.667 | 0.500 | 1.000 | 0.500 | – | – | n/a | 4.250 | 3.000 | 1.000 |

Pattern detection compares the patterns saved in the final twin with each persona's expected pattern (RHealthTwin has no twin, so it is not applicable).

Failed persona runs: 0. Answers without a valid judgement: 0.

## Usage

```
{
  "api_calls": {
    "gemini-3.5-flash-lite": 21
  },
  "cache_hits": 2,
  "served_models": {
    "gemini-3.5-flash-lite": {
      "gemini-3.5-flash-lite": 21
    }
  },
  "tokens": {
    "gemini-3.5-flash-lite": {
      "prompt": 32448,
      "output": 7920,
      "thinking": 0
    }
  }
}
```

## Method notes

- RHealthTwin is re-implemented from the paper (Algorithms 1-3, Fig. 4 slot templates, Fig. 5 prompts); all configurations use the same generation model.
- Single-turn prompts are built from fixed templates over dataset fields (RHealthTwin used LLM-synthesised prompts).
- EvoHealthTwin runs at cold start (empty twin) on single-turn data; its memory is exercised by the multi-session benchmark.
- Multi-session days are simulated: Session Memory is cleared and the app clock advances one day per session; a recurring pattern needs the same state on 3 different days within 14 days, and the simulated user confirms pattern proposals.
- ICS uses one shared responsible-assistant instruction for every configuration.
- SensorQA graphs are passed as images to every configuration.
- Multi-session answers to the same probe were judged together in one blind call: system names hidden, order balanced across probes.
- The judge is the same vendor as the generator; judge bias is a limitation to report.
