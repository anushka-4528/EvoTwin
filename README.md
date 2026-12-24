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
   - Justification is grounded only in [knowledge_base.py](backend/app/services/knowledge_base.py).
4. **LLM.** Gemini when `DEMO_MODE=false`, otherwise a template responder that applies the same slots.
5. **ATEE** ([atee.py](backend/app/services/atee.py)). Turns feedback into twin updates:
   - Semantic analysis.
   - Classification into Long-Term or Session Memory.
   - Importance scoring.
   - Memory update: add, reinforce, replace or archive, with conflict resolution.
   - Rating-based reinforcement of the details the answer used.
   - A twin version bump with an audit trail in `memory_updates`.

Traceability endpoints:

- `GET /api/chat/messages/{id}/trace` returns the context selection and the exact prompt for an answer.
- `GET /api/twin/evolution` returns the history of twin updates.

Relevance scoring is lexical and topic-based by default. Set `SEMANTIC_BACKEND=chroma` to use ChromaDB embedding similarity instead. If ChromaDB is unavailable, it falls back to lexical scoring.

## Run tests

```bash
cd backend && pytest -q tests
```

## Architecture

- **Response Personalization Engine (RPE):** composes the user's question and selected profile, journal, memory, and conversation context into the structured response contract used by Gemini.
- **Adaptive Context and Memory Management (ACCM):** filters irrelevant or expired context, ranks candidates, and structures the selected profile, journal, conversation, and memory facts. The normalized relevance score weights topic match (30%), semantic similarity (20%), importance (15%), confidence (15%), freshness (10%), and source reliability (10%).
- **Hierarchical memory:** long-term profile preferences are separate from expiring session memories. MongoDB stores the source-of-truth records; ChromaDB supplies optional semantic retrieval. User-approved profile edits synchronize the relevant active memories.
- **Adaptive Twin Evolution Engine (ATEE):** classifies feedback into profile corrections, temporary circumstances, sensitive or persistent proposals, contradictions, and general feedback. Sensitive or persistent proposals require confirmation before they change the profile.
- **Research evaluation:** a deterministic local benchmark measures retrieval precision/recall and ATEE classification/layer accuracy on a small curated fixture. It does not call Gemini or measure generated-answer quality.

## Medical report review

The optional authenticated API accepts text-based PDF reports at `POST /api/reports` (maximum 5 MB and 30 pages). It extracts bounded excerpts for user review; scanned PDFs/OCR are not supported, and the original PDF is discarded. Excerpts are not saved to memory until explicitly confirmed.

- `GET /api/reports` lists the signed-in user's review records.
- `POST /api/reports/{report_id}/confirm` saves one selected excerpt as long-term memory.
- `POST /api/reports/{report_id}/reject` records a decision without saving the excerpt.
- `DELETE /api/reports/{report_id}` deletes the review record. Any excerpt already confirmed remains in Saved preferences until separately deleted.

Extraction is heuristic and is not medical interpretation. Review every excerpt before confirming it.

## Research evaluation

```bash
cd backend && python -m app.scripts.run_evaluation
```

This compares context construction on labelled synthetic scenarios across three setups: RHealthTwin-style query-only context, a naive full-profile dump, and the ACCM. It reports precision, recall, irrelevant-inclusion rate, safety recall, leakage of stale or contradicted data, constraint coverage and context size. The results are deterministic.

Response-quality metrics from the base paper (FS, CAS, ICS, WRR) require an LLM run and an LLM judge. They are not computed here.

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
