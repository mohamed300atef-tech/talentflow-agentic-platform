"""Production FastAPI Service for TalentFlow Multi-Agent AI Orchestrator.

Exposes the full LangGraph StateGraph (Supervisor Router, ChromaDB Agentic RAG Advisor,
3-Layer Sandboxed Python Assessor + Evaluator-Optimizer Judge, Read-Only ReAct SQL Career
Matcher, and Native LangGraph HITL interrupt/resume) over typed REST endpoints plus a
built-in interactive Web UI.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from sprints_orchestrator.db_setup import initialize_sqlite_db
from sprints_orchestrator.graph import SprintsOrchestratorApp
from sprints_orchestrator.llm import is_groq_enabled
from sprints_orchestrator.tools.sql_tool import execute_readonly_sql

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ChatRequest(BaseModel):
    """Typed request payload for invoking the multi-agent LangGraph orchestrator."""

    learner_id: str = Field(
        default="SPR-1001",
        min_length=1,
        max_length=64,
        description="Learner identifier in sprints_learner_db.sqlite (e.g. SPR-1001, SPR-1013).",
    )
    message: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Natural-language query for the orchestrator.",
    )
    submitted_code: str = Field(
        default="",
        max_length=10000,
        description="Optional Python source code to grade inside the 3-layer sandbox.",
    )
    test_code: str = Field(
        default="",
        max_length=5000,
        description="Optional assert-based test cases executed against submitted_code.",
    )
    simulate_strict_judge: bool = Field(
        default=False,
        description="Enable multi-pass Evaluator-Optimizer refinement (capped at 3 iterations).",
    )
    session_id: str = Field(
        default="default",
        min_length=1,
        max_length=64,
        description="Session suffix combined with learner_id to form the MemorySaver thread_id.",
    )
    use_llm: bool = Field(
        default=True,
        description="Use Groq Live LLM when configured (True), or force zero-cost deterministic local synthesis (False).",
    )


class ChatResponse(BaseModel):
    """Structured multi-agent execution response with full observability trace."""

    learner_id: str
    session_id: str
    thread_id: str
    route: str
    routing_decision: dict[str, Any] = Field(default_factory=dict)
    interrupted: bool = False
    next_nodes: list[str] = Field(default_factory=list)
    interrupt_payload: dict[str, Any] | None = None
    final_response: str = ""
    rag_latency_ms: float | None = None
    rag_reflection_attempts: int | None = None
    citations: list[dict[str, Any]] = Field(default_factory=list)
    sandbox_result: dict[str, Any] | None = None
    grading_feedback: dict[str, Any] | None = None
    judge_evaluation: dict[str, Any] | None = None
    refinement_iterations: int | None = None
    sql_trace: list[str] = Field(default_factory=list)
    career_proposal: dict[str, Any] | None = None
    hitl_decision: dict[str, Any] | None = None
    unable_to_verify: dict[str, Any] | None = None
    handoff_log: list[dict[str, Any]] = Field(default_factory=list)


class HITLResumeRequest(BaseModel):
    """Human advisor decision payload to resume a paused LangGraph HITL interrupt."""

    learner_id: str = Field(..., min_length=1, max_length=64)
    session_id: str = Field(default="default", min_length=1, max_length=64)
    decision: Literal["approved", "rejected", "modified"]
    advisor_name: str = Field(default="Mohamed Atef El-Sayed", min_length=1, max_length=120)
    advisor_notes: str = Field(default="", max_length=1000)
    override_employer: str | None = Field(default=None, max_length=200)


class HealthResponse(BaseModel):
    """Service health and subsystem readiness payload."""

    status: Literal["ok"] = "ok"
    service: str = "talentflow-agentic-api"
    version: str = "2.0.0"
    vector_backend: str
    indexed_chunks: int
    groq_enabled: bool
    agents: list[str]


_orchestrator: SprintsOrchestratorApp | None = None


def get_orchestrator() -> SprintsOrchestratorApp:
    """Return the initialized singleton SprintsOrchestratorApp."""
    global _orchestrator
    if _orchestrator is None:
        initialize_sqlite_db()
        _orchestrator = SprintsOrchestratorApp()
    return _orchestrator


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite DB, ChromaDB vector index, and LangGraph on startup."""
    get_orchestrator()
    yield


app = FastAPI(
    title="TalentFlow Agentic AI Platform",
    description=(
        "Production Multi-Agent AI Orchestrator powered by LangGraph, ChromaDB Agentic RAG, "
        "3-Layer Sandboxed Python Assessment, Read-Only ReAct SQL, and Human-in-the-Loop (HITL) "
        "Governance exposed as a FastAPI microservice."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _build_chat_response(
    learner_id: str,
    session_id: str,
    raw: dict[str, Any],
) -> ChatResponse:
    state = raw.get("state") or {}
    curriculum_answer = state.get("curriculum_answer") or {}
    return ChatResponse(
        learner_id=learner_id,
        session_id=session_id,
        thread_id=f"{learner_id}::{session_id}",
        route=state.get("route", "unknown"),
        routing_decision=state.get("routing_decision") or {},
        interrupted=bool(raw.get("interrupted", False)),
        next_nodes=list(raw.get("next_nodes") or []),
        interrupt_payload=raw.get("interrupt_payload"),
        final_response=state.get("final_response", ""),
        rag_latency_ms=state.get("rag_latency_ms"),
        rag_reflection_attempts=state.get("rag_reflection_attempts"),
        citations=list(curriculum_answer.get("citations") or []),
        sandbox_result=state.get("sandbox_result"),
        grading_feedback=state.get("grading_feedback"),
        judge_evaluation=state.get("judge_evaluation"),
        refinement_iterations=state.get("refinement_iterations"),
        sql_trace=list(state.get("sql_trace") or []),
        career_proposal=state.get("career_proposal"),
        hitl_decision=state.get("hitl_decision"),
        unable_to_verify=state.get("unable_to_verify"),
        handoff_log=list(state.get("handoff_log") or []),
    )


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> HTMLResponse:
    """Serve the built-in interactive multi-agent demo UI."""
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        return HTMLResponse(
            "<h1>TalentFlow Agentic AI API</h1><p>Visit <a href='/docs'>/docs</a> for Swagger UI.</p>"
        )
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health() -> HealthResponse:
    """Verify service readiness, ChromaDB index count, and LLM mode."""
    orch = get_orchestrator()
    return HealthResponse(
        vector_backend=orch.vectorstore.backend_name,
        indexed_chunks=orch.vectorstore.ensure_indexed(),
        groq_enabled=is_groq_enabled(),
        agents=[
            "orchestrator_router",
            "advisor",
            "assessor_worker",
            "assessor_judge",
            "career_matcher",
            "hitl_review",
        ],
    )


@app.get("/learners", tags=["Database"])
def list_learners() -> dict[str, Any]:
    """Return verified learner records from the read-only SQLite database."""
    orch = get_orchestrator()
    res = execute_readonly_sql(
        "SELECT learner_id, name, bootcamp_track, completed_modules, "
        "python_assignment_score, target_salary_egp, preferred_employers, readiness_status "
        "FROM learners ORDER BY learner_id LIMIT 25",
        db_path=orch.config.learner_db_path,
    )
    if not res["ok"]:
        raise HTTPException(status_code=503, detail=res["fallback"])
    return {"count": len(res["rows"]), "learners": res["rows"]}


@app.post("/chat", response_model=ChatResponse, tags=["Orchestrator"])
def chat(req: ChatRequest) -> ChatResponse:
    """Run a single turn through the LangGraph multi-agent orchestrator."""
    orch = get_orchestrator()
    raw = orch.run_turn(
        learner_id=req.learner_id,
        user_query=req.message,
        submitted_code=req.submitted_code,
        test_code=req.test_code,
        simulate_strict_judge=req.simulate_strict_judge,
        session_suffix=req.session_id,
        use_llm=req.use_llm,
    )
    return _build_chat_response(req.learner_id, req.session_id, raw)


@app.post("/hitl/resume", response_model=ChatResponse, tags=["Governance"])
def resume_hitl(req: HITLResumeRequest) -> ChatResponse:
    """Resume a paused LangGraph HITL interrupt with a human advisor's decision."""
    orch = get_orchestrator()
    cfg = orch._thread_config(req.learner_id, req.session_id)
    snapshot = orch.graph.get_state(cfg)
    if not snapshot.next:
        raise HTTPException(
            status_code=409,
            detail=(
                f"No pending HITL interrupt found for thread '{req.learner_id}::{req.session_id}'. "
                "Trigger a career placement query on /chat first."
            ),
        )
    raw = orch.resume_hitl(
        learner_id=req.learner_id,
        decision=req.decision,
        advisor_name=req.advisor_name,
        advisor_notes=req.advisor_notes,
        override_employer=req.override_employer,
        session_suffix=req.session_id,
    )
    return _build_chat_response(req.learner_id, req.session_id, raw)
