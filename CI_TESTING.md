# EvoTwin GitHub Actions CI

The workflow is defined at `.github/workflows/evo-twin-ci.yml`.

## What it runs

### Backend
- Uses Python 3.11.
- Installs pinned dependencies from `backend/requirements.txt`.
- Runs the complete pytest suite in `backend/tests`.
- Runs the deterministic context-selection evaluation.
- Uploads JUnit test output and context-evaluation JSON as workflow artifacts.

The pytest environment is deliberately configured for offline/demo testing. It does not require Gemini credentials and must not be given production secrets. Tests should use the project's in-memory database test path.

### Frontend
- Uses Node.js 22.
- Installs from the committed `frontend/package-lock.json` using `npm ci`.
- Runs Oxlint.
- Runs TypeScript checking and the Vite production build.

## How to run it

1. Push this branch or open a pull request against `main`.
2. Open the repository's **Actions** tab.
3. Select **EvoTwin CI** to view the backend and frontend jobs.
4. Download `evotwin-backend-results` from a completed run to inspect JUnit and context-evaluation results.

The workflow does not run live Gemini calls, clinical response scoring, or the original RHT application. Those are separate research evaluations and are not covered by this CI workflow.

## Security notes

- No API keys are stored in the workflow.
- The workflow uses read-only repository permissions.
- The JWT value is a disposable CI-only placeholder and must never be reused outside CI.
- Do not add personal health data or production credentials to test fixtures or workflow artifacts.
