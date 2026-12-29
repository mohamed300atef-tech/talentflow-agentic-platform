# TalentFlow AI — Multi-Agent LangGraph, Agentic RAG & FastAPI Platform

[![tests](https://github.com/mohamed300atef-tech/talentflow-agentic-platform/actions/workflows/tests.yml/badge.svg)](https://github.com/mohamed300atef-tech/talentflow-agentic-platform/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.11_|_3.12_|_3.13-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph_StateGraph-1C3C3C)
![FastAPI](https://img.shields.io/badge/API-FastAPI_+_Uvicorn-009688?logo=fastapi&logoColor=white)
![ChromaDB](https://img.shields.io/badge/Vector_DB-ChromaDB-FF6F00)
![Pydantic](https://img.shields.io/badge/Schemas-Pydantic_v2-E92063)
![Docker](https://img.shields.io/badge/Container-Docker-2496ED?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-2563EB)

[![Live Demo](https://img.shields.io/badge/Live_Demo-Hugging_Face_Spaces-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/spaces/mohamet-atef/talentflow-agentic-platform)

**Live Demo:** https://huggingface.co/spaces/mohamet-atef/talentflow-agentic-platform  
**Author:** Mohamed Atef El-Sayed — AI Systems Engineer  

A production-ready **Multi-Agent AI Microservice** built with **LangGraph**, **ChromaDB Agentic RAG**, **FastAPI**, and **Docker**. It exposes a stateful Orchestrator-Worker graph over typed REST endpoints (plus a built-in interactive Web UI and OpenAPI Swagger docs at `/docs`) for curriculum advising, sandboxed Python grading, database-grounded career matching, and live Human-in-the-Loop (HITL) governance.

---

## Key Engineering Highlights

- **Stateful Multi-Agent LangGraph Orchestration:** Unified `StateGraph` with global `TypedDict` state, conditional routing, and `MemorySaver` session checkpointing (`thread_id = "{learner_id}::{session_id}"`) for strict multi-user context isolation.
- **Agentic RAG with ChromaDB & Self-Reflection:** Section-aware chunking into persistent ChromaDB cosine vectors with automated relevance grading, query rewriting, citations, and sub-15 ms local retrieval (verified `< 1000 ms` SLA in CI).
- **Production FastAPI Microservice + Built-In Web UI:** Typed Pydantic v2 endpoints (`POST /chat`, `POST /hitl/resume`, `GET /learners`, `GET /health`, `GET /docs`, and live interactive console at `/`) backed by FastAPI `lifespan` initialization and Docker containerization.
- **3-Layer Sandboxed Python Execution & Evaluator-Optimizer:** Grades untrusted Python code inside an AST-audited, isolated `python -I` subprocess with restricted builtins and hard timeouts, paired with a secondary **LLM-as-a-Judge** refinement loop capped at `<= 3` iterations.
- **Zero-Hallucination Read-Only ReAct SQL + Live HITL Interrupt/Resume:** Queries live SQLite learner & hiring-partner records in strict read-only URI mode (`?mode=ro`), returns structured `"Unable to verify"` fallbacks on errors, and pauses high-stakes career referrals via LangGraph's native `interrupt()` until approved, modified, or rejected over `POST /hitl/resume`.
- **Groq LLM + Offline Resilience:** Uses live Groq Chat Completions when `GROQ_API_KEY` is configured and degrades cleanly to deterministic local synthesis when running offline or without an API key.

---

## System Architecture

```text
                +-------------------------------------------+
                |   FastAPI Microservice (Uvicorn / Docker) |
                |  GET /  ·  GET /docs  ·  GET /health      |
                |  POST /chat  ·  POST /hitl/resume         |
                +---------------------+---------------------+
                                      |
                                      v
                +-------------------------------------------+
                |       Orchestrator Supervisor Node        |
                |  (Typed RoutingDecision + Handoff Log)    |
                +---------+-----------+-----------+---------+
                          |           |           |
           +--------------+           |           +------------------+
           v                          v                              v
+---------------------+  +-----------------------+    +----------------------------+
|   Advisor Agent     |  |    Assessor Worker    |    |    Career Matcher Agent    |
| (Agentic RAG +      |  | (3-Layer Sandboxed    |    |  (Read-Only ReAct SQL +    |
|  ChromaDB +         |  |  Python REPL +        |    |   Zero-Hallucination       |
|  Self-Reflection)   |  |  Automated Asserts)   |    |   Employer & Salary Match) |
+----------+----------+  +-----------+-----------+    +-------------+--------------+
           |                         |                              |
           |                         v                              v
           |             +-----------------------+    +----------------------------+
           |             |    Assessor Judge     |    |     HITL Review Gate       |
           |             | (Evaluator-Optimizer, |    | (LangGraph interrupt() ->  |
           |             |  Capped <= 3 Passes)  |    |  POST /hitl/resume)        |
           |             +-----------+-----------+    +-------------+--------------+
           |                         |                              |
           +-------------------------+------------------------------+
                                     |
                                     v
                         [ Typed ChatResponse JSON ]
```

---

## REST API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Interactive Web UI with 1-click presets for RAG, Grading, Exploit Defense & Live HITL |
| `GET` | `/docs` | Interactive OpenAPI / Swagger UI |
| `GET` | `/health` | Readiness probe (ChromaDB backend, indexed chunk count, LLM mode, active agents) |
| `GET` | `/learners` | Read-only SQLite query returning sample learner profiles |
| `POST` | `/chat` | Execute a turn through the LangGraph multi-agent orchestrator |
| `POST` | `/hitl/resume` | Resume a paused LangGraph `interrupt()` checkpoint (`approved` / `modified` / `rejected`) |

### Example `curl` Workflow

```bash
# 1. Health check
curl http://localhost:8000/health

# 2. Agentic RAG curriculum query
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "learner_id": "SPR-1001",
    "session_id": "demo_rag",
    "message": "How does Sprint 2 isolate learner memory and enforce the Evaluator-Optimizer cap?"
  }'

# 3. Trigger Career Matcher HITL interrupt
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "learner_id": "SPR-1013",
    "session_id": "demo_hitl",
    "message": "Check my placement readiness and employer matches for Fawry and e& Egypt."
  }'

# 4. Resume the paused LangGraph checkpoint as a human advisor
curl -X POST http://localhost:8000/hitl/resume \
  -H "Content-Type: application/json" \
  -d '{
    "learner_id": "SPR-1013",
    "session_id": "demo_hitl",
    "decision": "approved",
    "advisor_name": "Mohamed Atef El-Sayed",
    "advisor_notes": "Cleared for partner referral."
  }'
```

---

## Quick Start (Local & Docker)

### Run Locally with Uvicorn

```bash
# 1. Clone the repository
git clone https://github.com/mohamed300atef-tech/talentflow-agentic-platform.git
cd talentflow-agentic-platform

# 2. Create a virtual environment & install dependencies
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

# 3. Optional: add GROQ_API_KEY in .env (works offline with deterministic fallback too)
cp .env.example .env

# 4. Initialize SQLite DB & launch FastAPI server
python -m sprints_orchestrator.db_setup
uvicorn sprints_orchestrator.api:app --reload --port 8000
# Open http://localhost:8000 (Web UI) or http://localhost:8000/docs (Swagger)

# 5. Run the full automated test suite (orchestrator + FastAPI integration tests)
pytest -v
```

### Run with Docker

```bash
docker build -t talentflow-agentic-platform .
docker run --rm -p 8000:8000 -e PORT=8000 talentflow-agentic-platform
```

---

## Automated Verification Suite

All claims are verified by `pytest` across **21 automated tests** (`tests/test_orchestrator.py` + `tests/test_api.py`):

| Category | Verified Behavior | Test Module |
|---|---|---|
| **FastAPI Service** | `/health`, `/`, `/docs`, `/learners`, `/chat`, `/hitl/resume`, and `409 Conflict` guard | `tests/test_api.py` |
| **Agentic RAG SLA** | ChromaDB persistent cosine vector store retrieval `< 1000 ms` + self-reflection & citations | `tests/test_orchestrator.py`, `tests/test_api.py` |
| **Sandbox Security** | AST gatekeeper + `python -I` subprocess + timeout blocking `os`, `subprocess`, MRO & loops | `tests/test_orchestrator.py`, `tests/test_api.py` |
| **Evaluator-Optimizer** | LLM-as-a-Judge refinement loop strictly capped at `<= 3` iterations | `tests/test_orchestrator.py`, `tests/test_api.py` |
| **SQL Safety & Fallback** | Read-only SQLite URI (`?mode=ro`) + structured `"Unable to verify"` fallback | `tests/test_orchestrator.py`, `tests/test_api.py` |
| **HITL Governance** | Native LangGraph `interrupt()` + `Command(resume=...)` via REST & Python API | `tests/test_orchestrator.py`, `tests/test_api.py` |
| **Session Isolation** | `MemorySaver` checkpoints strictly isolated per `thread_id` | `tests/test_orchestrator.py` |

---

## Project Structure

```text
talentflow-agentic-platform/
├── src/sprints_orchestrator/
│   ├── api.py                   # FastAPI microservice (/chat, /hitl/resume, /learners, /health)
│   ├── static/index.html        # Built-in interactive multi-agent demo console
│   ├── graph.py                 # Unified LangGraph StateGraph + MemorySaver
│   ├── state.py                 # Global TypedDict OrchestratorState
│   ├── schemas.py               # Pydantic v2 contracts, Prompt Templates & Parsers
│   ├── llm.py                   # Live Groq LLM client with offline fallback
│   ├── rag/vectorstore.py       # Document chunking & ChromaDB retrieval pipeline
│   ├── tools/python_repl.py     # 3-layer AST + isolated subprocess Python sandbox
│   ├── tools/sql_tool.py        # Read-only SQLite tool + 'Unable to verify' guard
│   └── agents/                  # Advisor (Agentic RAG), Assessor + Judge, Career SQL, HITL
├── tests/
│   ├── test_orchestrator.py     # 12 core LangGraph, RAG, OOD, sandbox & HITL tests
│   └── test_api.py              # 9 FastAPI REST & live interrupt/resume integration tests
├── Dockerfile                   # Non-root production image (Hugging Face Spaces & Docker ready)
├── .github/workflows/tests.yml  # CI: pytest on Python 3.11, 3.12 and 3.13
└── data/                        # Curriculum markdown docs & SQLite learner/partner database
```

---

## Author

**Mohamed Atef El-Sayed**  
AI Systems Engineer — Agentic AI, LangGraph, RAG Systems & FastAPI Production Engineering  
GitHub: [@mohamed300atef-tech](https://github.com/mohamed300atef-tech)
