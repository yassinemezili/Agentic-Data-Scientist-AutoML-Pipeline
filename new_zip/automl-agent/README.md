# Agentic Data Scientist & AutoML Pipeline

Upload a messy CSV and describe a goal in plain language ("Predict customer churn"). An agent profiles the data,
runs EDA, plans the cleaning, **writes scikit-learn / XGBoost code with a local LLM**, runs it in an **isolated Docker
sandbox**, fixes its own errors (max 3 retries), compares models, and produces a **PDF report**. Progress streams live to the UI.

```
Browser (React, from Figma) ──HTTP/SSE──> FastAPI ──thread──> LangGraph agent ──HTTP──> Ollama (Qwen2.5-Coder)
                                                                   │
                                                          Docker SDK ──> sandbox container
                                                          (no network, read-only FS, CPU/RAM/time limits)
```

Graph: `load_profile → eda → plan → codegen → sandbox_exec → evaluate → report`, with `sandbox_exec/evaluate → fix_code`
(max 3 retries, traceback fed back) and a failure report if the code can't be repaired.

## Requirements
- Docker (with Compose v2)
- [Ollama](https://ollama.com) with a Qwen2.5-Coder model: `ollama pull qwen2.5-coder:7b-instruct` (14B gives better code)
- Linux only: start Ollama with `OLLAMA_HOST=0.0.0.0` so containers can reach it

## Quick start (Docker)
```bash
cp .env.example .env          # set HOST_DATA_DIR to the absolute path of ./data
mkdir -p data
docker compose up --build     # builds the UI, the backend and the sandbox image
```
Open http://localhost:8000.

Check the sandbox guarantees once (needs `pip install docker`):
```bash
python backend/scripts/sandbox_check.py     # run with DATA_DIR/HOST_DATA_DIR pointing at ./data
```
Expected: 5 × PASS (network blocked, read-only mounts, libraries present, timeout, memory limit).

## Local development (no Docker for the app)
```bash
docker build -t automl-sandbox:latest sandbox/
pip install -r backend/requirements.txt
OLLAMA_BASE_URL=http://localhost:11434 uvicorn app.main:app --app-dir backend --reload --port 8000
cd frontend && npm install && npm run dev      # http://localhost:5173 (proxies /api to :8000)
```

## Configuration (`.env`)
| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | `http://host.docker.internal:11434` / `qwen2.5-coder:7b-instruct` | LLM endpoint and model |
| `SANDBOX_IMAGE` | `automl-sandbox:latest` | Image for generated code |
| `SANDBOX_TIMEOUT_S` / `SANDBOX_MEM` / `SANDBOX_CPUS` | `300` / `2g` / `2` | Per-run limits |
| `MAX_UPLOAD_MB` | `100` | CSV size limit |
| `HOST_DATA_DIR` | – | Host path of `./data` (required with Compose) |

## API (all under `/api`)
| Method | Path | Purpose |
|---|---|---|
| POST | `/upload` | CSV upload → profile, preview, detected targets/task types |
| POST | `/run` | `{dataset_id, objective, target?, task_type?}` → `{job_id}` |
| GET | `/status/{id}` | Job state, 8 UI steps, model progress |
| GET | `/events/{id}` | SSE: `step`, `models`, `model`, `log`, `retry`, `node_start/end`, `error`, `done` |
| GET | `/results/{id}` (+ `/eda`, `/models`) | EDA, metrics, limitations |
| GET | `/artifacts/{id}/{name}.png` | Charts |
| GET | `/report/{id}` | PDF (`?download=true` to force download) |
| GET | `/projects`, `/stats`, `/reports`, `/datasets` | Dashboard and list pages |

## Design notes
- **The LLM writes** the cleaning code, the `ColumnTransformer` and the model definitions. **A trusted harness**
  (`sandbox/harness.py`, baked into the sandbox image) does the 80/20 split, 5-fold CV (preprocessing refit per fold),
  metrics, plots and `metrics.json`, so results always follow one schema. The best model is chosen on CV, never on the test set.
- Task type (classification vs regression) is detected from the target column; the planner cannot override it.
- Generated code is statically checked (syntax, banned imports) before running, and only `/output` is writable.

## Security notes
- The backend container has the Docker socket, which is effectively root on the host. Acceptable for a local demo; do not expose it publicly.
- The sandbox has no network, a read-only root filesystem, dropped capabilities, and CPU/RAM/time limits.

## Known limitations
- One job at a time (queue). Arabic text is not rendered in the PDF (no RTL shaping).
- A 7B model may need several fix attempts; if reports show "code still failing", try the 14B model.
- Model hyperparameters are not tuned.

## Layout
`backend/app` (FastAPI, agent, report) · `sandbox/` (image + harness) · `frontend/` (Vite + React + TypeScript) ·
`docker-compose.yml` · `.env.example`
