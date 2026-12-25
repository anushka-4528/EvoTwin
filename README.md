# EvoTwin

EvoTwin is an educational wellness app that helps people track daily well-being, remember their preferences, and get suggestions shaped around their goals and routines. It is a prototype, not a medical service.

## Features

- Create an account and get guided through setting up your profile
- Record sleep, activity, hydration, food choices, stress, and notes
- Ask the assistant questions and see which personal details shaped its answer
- Keep preferences for future suggestions and separate notes for today
- Review and confirm sensitive or persistent profile changes suggested from feedback
- Upload text-based medical reports for excerpt review; save only excerpts you confirm
- Review progress, try different daily values, and update your profile
- Download or delete your saved information
- Use built-in example suggestions without connecting another AI service
- Optionally connect Google Gemini for live chat responses

When Gemini is enabled, chat messages and relevant profile, journal, or memory context are sent to Google to generate a response. Use synthetic demo data only.

## Local development

1. Create the environment file:
   ```bash
   cp .env.example .env
   ```
   For live Gemini chat, set `GEMINI_API_KEY` in `.env` and set `DEMO_MODE=false`. Keep the key private and never commit `.env`.
2. Start MongoDB locally on port 27017.
3. Install backend requirements:
   ```bash
   cd backend && python3 -m pip install -r requirements.txt
   ```
4. Install frontend dependencies:
   ```bash
   cd frontend && npm install
   ```
5. Start backend:
   ```bash
   cd backend && uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
   ```
6. Start frontend:
   ```bash
   cd frontend && npm run dev -- --host 0.0.0.0 --port 5173
   ```

## Docker

```bash
docker compose up --build
```

## Seed demo data

```bash
cd backend && python -m app.scripts.seed_demo
```

## Train ML model

```bash
cd backend && python -m app.scripts.train_model
```

## How a question is answered (EvoHealthTwin pipeline)

EvoHealthTwin extends the RHealthTwin framework (Responsible Prompt Engine, RPE) with an evolving digital twin:

1. **Hierarchical Digital Twin.** Long-Term Memory (the structured profile plus saved memories) and Session Memory (notes for today, the recent journal and the current conversation).
2. **ACCM** ([accm.py](backend/app/services/accm.py)). Builds the context for each question in four stages:
   - **Discovery** gathers every candidate detail from the twin.
   - **Validation** drops empty, stale, low-confidence, consent-restricted, duplicate and contradicted details.
   - **Ranking** scores each detail by relevance, importance, confidence and recency, then applies a relevance gate, a score threshold and a top-k limit.
   - **Structuring** groups the selected details into sections (medical, preferences, lifestyle, and so on).
   - Every exclusion is recorded with a reason.
3. **RPE** ([rpe.py](backend/app/services/rpe.py)). Fills RHealthTwin's slots (UQ, CP, J, ROLE, TONE, FILT, FE) and composes the system instruction and user prompt.
   - CP is the ACCM context profile.
   - FILT adds constraints taken from the twin: avoided activities, allergens, diet and reported conditions. It also escalates red flags.
   - TONE follows communication preferences learned from feedback.
   - Justification is grounded in guideline passages retrieved by LlamaIndex ([knowledge_retrieval.py](backend/app/services/knowledge_retrieval.py)) from vetted documents in `backend/data/guidelines/` plus the curated entries in [knowledge_base.py](backend/app/services/knowledge_base.py). The model may cite nothing else.
4. **LLM.** Gemini when `DEMO_MODE=false`, otherwise a template responder that applies the same slots.
5. **ATEE** ([atee.py](backend/app/services/atee.py)). Turns feedback, and facts users state in chat ("I'm vegetarian"), into twin updates:
   - Semantic analysis; questions and passing remarks are ignored.
   - Classification into Long-Term or Session Memory.
   - Importance scoring.
   - Memory update: add, reinforce, replace or archive, with conflict resolution. Sensitive or persistent changes wait for the user's confirmation.
   - Rating-based reinforcement of the details the answer used.
   - Recurring patterns ([pattern_service.py](backend/app/services/pattern_service.py)): a temporary state (tiredness, stress, headaches, poor sleep...) reported on 3 different days within 14 days (`PATTERN_MIN_DAYS`, `PATTERN_WINDOW_DAYS`) is proposed as a long-term pattern such as "Often reports feeling tired or exhausted". Several mentions on one day count once. Nothing is saved until the user confirms; after a decline, only later days count, so it is not asked again straight away. Patterns are treated as health data: encrypted, never written to ChromaDB, never weakened by ratings, recorded only with health consent and purged when it is withdrawn.
   - A twin version bump with an audit trail in `memory_updates`.

Each answer also stores a support confidence score (`confidence_score`), its latency and the twin version it used.

Traceability endpoints:

- `GET /api/chat/messages/{id}/trace` returns the context selection and the exact prompt for an answer.
- `GET /api/twin/evolution` returns the history of twin updates.

Semantic retrieval (FR7): memories are embedded with all-MiniLM-L6-v2 into ChromaDB, and the ACCM uses their similarity to the question alongside topic and keyword relevance (`SEMANTIC_BACKEND=chroma`, the default). If ChromaDB is unavailable it falls back to lexical scoring. Sensitive health categories are never written to ChromaDB.

## Security and privacy

- **Encryption at rest.** Sensitive health fields (conditions, allergies, medications, measurements, women's health), memory contents, messages, prompts, feedback and report excerpts are encrypted with Fernet before they reach MongoDB ([encryption.py](backend/app/database/encryption.py)). Set `FIELD_ENCRYPTION_KEY` (generate one with `python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"`) and keep it out of the database and source control; it is required when `ENVIRONMENT=production`. Encrypt data written before this existed with `python -m app.scripts.encrypt_existing`.
- **Authentication and roles.** JWT bearer tokens; disabled accounts are rejected on every request. Roles: `user`, `admin`, `researcher`, `support`. Emails in `ADMIN_EMAILS` become administrators on sign-up or login, and administrators assign other roles.
- **Rate limiting.** 10 requests/minute on login and registration, 120/minute elsewhere (`AUTH_RATE_LIMIT`, `DEFAULT_RATE_LIMIT`).
- **Audit and monitoring.** Administrative, research and support actions go to `audit_log`; failed logins, Gemini errors and unhandled server errors go to `system_events` (no health data).
- **HTTPS** is provided by the deployment (reverse proxy or cloud load balancer) in front of the API.

## Roles and their pages

| Role | Page | What it does |
|---|---|---|
| Administrator | `/admin` | Manage users, roles and disabled accounts; usage and performance report; data security and compliance checks; audit log. |
| Researcher | `/research` | Personalization effectiveness (helpful rate by twin version and domain, ATEE actions); anonymized CSV/JSON export; context benchmark. |
| Technical support | `/support` | Database, vector store, LLM and guideline-index status; system event log; retry pending vector syncs; rebuild the guideline index. |

Research data includes only users who opted in (Settings, "Research participation"). Participants appear under keyed pseudonyms with age bands; no messages, health details or other free text are exported; breakdowns and exports need at least 5 participants; every export is audited.

## Run tests

```bash
cd backend && pytest -q tests
```

Tests are offline: `tests/conftest.py` forces demo mode and blanks the Gemini key even if `.env` has a real one.

## Medical report review

The optional authenticated API accepts text-based PDF reports at `POST /api/reports` (maximum 5 MB and 30 pages). It extracts bounded excerpts for user review; scanned PDFs/OCR are not supported, and the original PDF is discarded. Excerpts are not saved to memory until explicitly confirmed.

- `GET /api/reports` lists the signed-in user's review records.
- `POST /api/reports/{report_id}/confirm` saves one selected excerpt as long-term memory.
- `POST /api/reports/{report_id}/reject` records a decision without saving the excerpt.
- `DELETE /api/reports/{report_id}` deletes the review record. Any excerpt already confirmed remains in Saved preferences until separately deleted.

Extraction is heuristic and is not medical interpretation. Review every excerpt before confirming it.

## Research evaluation

Three evaluations, from cheapest to most complete:

1. **Local retrieval benchmark** (deterministic, no API calls): `cd backend && python -m app.scripts.run_evaluation`. Retrieval precision/recall and ATEE classification accuracy on a small curated fixture; shown at `GET /api/research/evaluation`.
2. **Context construction benchmark** (deterministic, no API calls): ACCM vs. RHealthTwin-style query-only context vs. a full-profile dump on labelled scenarios; `GET /api/research/context-evaluation` (researchers).
3. **Live comparison with RHealthTwin** ([run_comparison.py](backend/app/evaluation/run_comparison.py)), which calls Gemini:

```bash
cd backend
python -m app.evaluation.run_comparison --dry-run                 # planned API calls, no spending
python -m app.evaluation.run_comparison --per-dataset 15 --run-name pilot
python -m app.evaluation.run_comparison --per-dataset 200 --run-name full   # roughly RHealthTwin's 15% scale
```

- **Single-turn benchmark** on RHealthTwin's datasets (MentalChat16K, MTS-Dialog, NutriBench v2, SensorQA, downloaded automatically) with patient- and provider-side prompts. Configurations: zero-shot, few-shot, system instruction, RHealthTwin (Algorithms 1-2 re-implemented from the paper) and EvoHealthTwin. Metrics: BLEU, ROUGE-L, BERTScore, and FS, CAS, ICS, WRR from a blind LLM judge (Gemini 2.5 Pro by default).
- **Multi-session benchmark**: eight personas over 3-5 simulated days who state facts, mention temporary states and give feedback; later probes check that facts are respected, style feedback is followed, temporary states do not leak, a recurring state becomes a pattern that is used (Nina: tired on 3 of 5 days) and a state seen only twice does not (Omar: headaches on 2 of 4 days). The final twin is also checked for the expected pattern. Configurations: RHealthTwin (with Algorithm 3 template updates persisting), EvoHealthTwin, and ablations without the ATEE and without the ACCM.

All calls are cached in `backend/data/benchmarks/cache.sqlite`, so runs resume after interruption and repeats are free. Results, with 95% bootstrap confidence intervals, are written to `backend/data/benchmarks/results/<run-name>/` (`report.md`, `summary.json`, `results.jsonl`). Method notes and limitations are at the end of each report.

## URLs

- Frontend: http://localhost:5173
- FastAPI docs: http://localhost:8000/docs
- Health check: http://localhost:8000/health

## Important limitations

- This is a research and educational wellness prototype.
- It does not replace professional medical evaluation.
- Report excerpt classification is heuristic and can be incorrect; scanned PDFs are not processed.
- The curated local benchmark is too small to establish clinical quality, user outcomes, or model performance.
- Use synthetic demo data only.
