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

## Local development

1. Create the environment file:
   ```bash
   cp .env.example .env
   ```
   Replace the `GEMINI_API_KEY` placeholder in `.env` with a key stored only on your machine. The example enables explicit demo mode; set `DEMO_MODE=false` to require Gemini rather than using demo responses. Do not commit `.env`.
2. Start MongoDB locally on port 27017 and ChromaDB on port 8001, or use Docker Compose.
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

## Run tests

```bash
cd backend && python -m pytest -q -p no:asyncio
```

## Architecture

- **Response Personalization Engine (RPE):** composes the user's question and selected context into the structured response contract used by Gemini. When demo mode is enabled, the application can return local example responses instead.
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

The command writes `backend/data/evaluation_report.json`; authenticated `GET /api/research/evaluation` returns that report when present, otherwise `status: not_run`. The included synthetic fixture currently contains 4 queries, 6 memories, and 6 feedback cases. Its measured retrieval Precision@3 / Recall@3 are 0.0000 / 0.0000 for the no-memory baseline, 0.2500 / 0.5000 for static context, and 0.4167 / 1.0000 for ACCM. ATEE classification and memory-layer accuracy are both 1.0000 on those six curated cases. These small fixture results are not clinical-quality evidence or generalization claims.

Gemini response quality, latency, and MongoDB/ChromaDB persistence are not measured by this local benchmark. Live service validation requires a locally configured Gemini key and running database/vector services.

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
