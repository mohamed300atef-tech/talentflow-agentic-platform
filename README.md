# TalentFlow AI v3 — Production Multi-Agent LangGraph, Semantic RAG & Governance Platform

[![tests](https://github.com/mohamed300atef-tech/talentflow-agentic-platform/actions/workflows/tests.yml/badge.svg)](https://github.com/mohamed300atef-tech/talentflow-agentic-platform/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.11_|_3.12_|_3.13-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph_StateGraph-1C3C3C)
![FastAPI](https://img.shields.io/badge/API-FastAPI_+_Uvicorn-009688?logo=fastapi&logoColor=white)
![ChromaDB](https://img.shields.io/badge/Vector_DB-ChromaDB_+_ONNX-FF6F00)
![PostgreSQL](https://img.shields.io/badge/Checkpointer-Postgres_%7C_SQLite-336791?logo=postgresql&logoColor=white)
![Security](https://img.shields.io/badge/Auth-HS256_JWT_+_RBAC-16A34A)
![Docker](https://img.shields.io/badge/Container-Docker_Compose-2496ED?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-2563EB)

[![Live Demo](https://img.shields.io/badge/Live_Demo-Hugging_Face_Spaces-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/spaces/mohamet-atef/talentflow-agentic-platform)

**Live Demo:** https://huggingface.co/spaces/mohamet-atef/talentflow-agentic-platform  
**Author:** Mohamed Atef El-Sayed — AI Systems Engineer  

A production-grade **Multi-Agent AI Platform** built with **LangGraph**, **ChromaDB Semantic RAG**, **FastAPI**, **PostgreSQL / SQLite Persistent Checkpointing**, **JWT RBAC**, and **Docker Compose**. It exposes a stateful Orchestrator-Worker graph over typed REST endpoints (plus a responsive 4-tab Web Console, synced Hugging Face Spaces Gradio app in `hf_space/app.py`, and OpenAPI Swagger docs at `/docs`).

---

## Key Engineering Highlights (v3.0)

- **Stateful Multi-Agent LangGraph + Persistent Checkpointing:** Unified `StateGraph` with global `TypedDict` state, bilingual LLM/deterministic intent routing, and automatic `PostgresSaver` → `SqliteSaver` → `MemorySaver` checkpointing so paused HITL interrupts and multi-turn threads survive container restarts.
- **Pluggable Semantic & Multilingual RAG (ChromaDB):** Supports neural **ONNX `all-MiniLM-L6-v2`** (zero-PyTorch, bundled with ChromaDB), optional **`sentence-transformers` multilingual embeddings**, OpenAI-compatible remote embeddings, and an upgraded **Arabic + English n-gram fallback** — paired with self-reflection grading, citations, and `< 1000 ms` retrieval SLA.
- **4-Layer Hardened Python Sandbox + Real LLM-as-a-Judge:** AST-audits **both `submitted_code` AND `test_code`** (module allowlist + dunder/frame escape block + memory/exponentiation DoS guards), runs inside an isolated `python -I` subprocess with scrubbed host secrets, POSIX `RLIMIT_AS`/`RLIMIT_CPU`/`RLIMIT_FSIZE`, and a secondary LLM-as-a-Judge loop strictly capped at `<= 3` iterations.
- **Zero-Hallucination Read-Only SQL + Live HITL Pending Queue:** Queries `sprints_learner_db.sqlite` in parameterized read-only URI mode (`?mode=ro`), pauses high-stakes referrals via native LangGraph `interrupt()`, persists them in a live **HITL Queue** (`GET /hitl/queue`), and resumes via `POST /hitl/resume` (`approved` / `modified` / `rejected`).
- **Enterprise Security, RBAC & Observability:**
  - RFC 7519 **HS256 JWT Authentication** + PBKDF2-SHA256 salted password hashes with strict **RBAC roles** (`learner`, `advisor`, `admin`).
  - Thread-safe **Sliding-Window Rate Limiter** (`429 Too Many Requests` + `X-RateLimit-*` / `Retry-After` headers) and configurable CORS allowlist.
  - Per-turn & platform-wide **Token & USD Cost Telemetry** (`GET /metrics`), **Admin CRUD** for learners & live curriculum indexing, and **Exportable Markdown / Print-PDF Reports** (`GET /reports/{thread_id}`).

---

## REST API Endpoints

| Method | Endpoint | Access | Purpose |
|---|---|---|---|
| `GET` | `/` | Public | Built-in 4-tab responsive Web Console (Chat Thread, HITL Queue, Data Explorer, Telemetry) |
| `GET` | `/docs` | Public | Interactive OpenAPI / Swagger UI |
| `GET` | `/health` | Public | Readiness probe (vector/embedding backend, checkpointer backend, indexed chunks, pending HITL) |
| `POST` | `/auth/login` | Public | Authenticate and receive a signed HS256 JWT (`learner`, `advisor`, `admin`) |
| `GET` | `/auth/me` | Authenticated | Inspect active principal and RBAC role |
| `POST` | `/chat` | Authenticated | Run a turn through LangGraph with rate limiting and token telemetry |
| `GET` | `/hitl/queue` | Advisor / Admin | List pending & resolved HITL referrals persisted in SQLite |
| `POST` | `/hitl/resume` | Advisor / Admin | Resume a paused LangGraph `interrupt()` (`approved` / `modified` / `rejected`) |
| `GET` | `/learners` · `/partners` | Authenticated | Read-only SQLite queries (learner role is scoped to own `learner_id`) |
| `GET` | `/sessions` · `/sessions/{id}/history` | Authenticated | Browse persisted multi-turn session history |
| `GET` | `/reports/{thread_id}` | Authenticated | Download formatted Markdown (`?format=markdown`) or print-ready HTML/PDF (`?format=html`) |
| `GET` | `/metrics` | Authenticated | Platform-wide token usage, estimated USD cost, latency, exploits blocked & HITL KPIs |
| `POST` / `DELETE` | `/admin/learners` | Admin | Create, update, or remove learner records in SQLite |
| `POST` | `/admin/curriculum` | Admin | Upload new `.md`/`.txt` curriculum documents and index immediately into ChromaDB |

> **Demo Accounts (seeded for local/staging testing):**
> - Learner (`SPR-1001`): `learner` / `learner123`
> - Advisor (HITL Sign-Off): `advisor` / `advisor123`
> - Admin (Full CRUD + Indexing): `admin` / `admin123`

---

## Quick Start (Local & Docker Compose)

### Option A: Full Production Stack with Docker Compose (FastAPI + PostgreSQL 16 + ONNX Semantic RAG + JWT Auth)

```bash
cp .env.example .env
# Add your GROQ_API_KEY and a strong TALENTFLOW_JWT_SECRET in .env
docker compose up --build
# Open http://localhost:8000 (Web Console) or http://localhost:8000/docs (Swagger)
```

### Option B: Run Locally with Uvicorn

```bash
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

python -m sprints_orchestrator.db_setup
uvicorn sprints_orchestrator.api:app --reload --port 8000
```

### Run the Full Automated Verification Suite (36 Tests)

```bash
pytest -v
```

---

## Project Structure

```text
talentflow-agentic-platform/
├── src/sprints_orchestrator/
│   ├── api.py                   # FastAPI v3 service (Auth, RBAC, HITL Queue, Admin CRUD, Reports, Metrics)
│   ├── auth.py                  # HS256 JWT, PBKDF2-SHA256 hashing & RBAC dependencies
│   ├── rate_limit.py            # Thread-safe sliding-window rate limiter (429 + headers)
│   ├── persistence.py           # PostgresSaver -> SqliteSaver -> MemorySaver + SessionStore
│   ├── reports.py               # Exportable Markdown & print-ready HTML/PDF report generator
│   ├── graph.py                 # Unified LangGraph StateGraph + bilingual LLM/deterministic router
│   ├── llm.py                   # Groq Chat Completions + structured JSON + token/USD telemetry
│   ├── rag/vectorstore.py       # ChromaDB + ONNX MiniLM / SentenceTransformers / Arabic-aware fallback
│   ├── tools/python_repl.py     # 4-layer sandbox auditing BOTH code & test_code + RLIMIT + DoS guards
│   ├── tools/sql_tool.py        # Read-only SQLite URI (?mode=ro) + 'Unable to verify' fallback
│   ├── agents/                  # Advisor RAG, Assessor + LLM-as-a-Judge, Career SQL, HITL Review
│   └── static/index.html        # Built-in responsive 4-tab B2B Web Console
├── hf_space/
│   ├── app.py                   # Synced Hugging Face Spaces Gradio v3 console
│   └── requirements.txt         # Ready-to-deploy HF Spaces dependencies
├── tests/
│   ├── test_orchestrator.py     # Core LangGraph, RAG SLA, sandbox, OOD & HITL tests
│   ├── test_api.py              # FastAPI REST & interrupt/resume integration tests
│   └── test_production_upgrades.py  # Sandbox test_code/DoS, JWT RBAC, 429, persistence & UI regression tests
├── docker-compose.yml           # One-command API + PostgreSQL 16 production stack
├── Dockerfile                   # Non-root production container image
└── .github/workflows/tests.yml  # CI matrix on Python 3.11, 3.12, and 3.13
```

---

## Author

**Mohamed Atef El-Sayed**  
AI Systems Engineer — Agentic AI, LangGraph, RAG Systems & FastAPI Production Engineering  
GitHub: [@mohamed300atef-tech](https://github.com/mohamed300atef-tech)
