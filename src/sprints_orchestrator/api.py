"""Production FastAPI Service for TalentFlow Multi-Agent AI Orchestrator (v3.0).

Exposes the full LangGraph StateGraph over typed REST endpoints with:
- RFC 7519 HS256 JWT Authentication & RBAC (`learner`, `advisor`, `admin`)
- Sliding-Window Rate Limiting (`429 Too Many Requests` + `X-RateLimit-*` headers)
- Persistent Checkpointing (`PostgresSaver` -> `SqliteSaver` -> `MemorySaver`)
- Live HITL Pending Queue (`GET /hitl/queue`, `POST /hitl/resume`)
- Multi-Turn Session History (`GET /sessions`, `GET /sessions/{thread_id}/history`)
- Learner & Hiring Partner Explorer + Admin CRUD (`GET /learners`, `GET /partners`, `/admin/learners`)
- Dynamic Curriculum Upload & Auto-Indexing (`GET /curriculum`, `POST /admin/curriculum`)
- Exportable Markdown/HTML Reports (`GET /reports/{thread_id}`)
- Token & USD Cost Observability (`GET /metrics`, per-turn `token_usage`)
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from sprints_orchestrator.auth import (
    AuthStore,
    AuthUser,
    LoginRequest,
    LoginResponse,
    create_access_token,
    get_current_user,
    is_auth_required,
    require_roles,
)
from sprints_orchestrator.db_setup import initialize_sqlite_db
from sprints_orchestrator.graph import SprintsOrchestratorApp
from sprints_orchestrator.llm import is_groq_enabled
from sprints_orchestrator.rate_limit import enforce_rate_limit
from sprints_orchestrator.reports import generate_html_report, generate_markdown_report
from sprints_orchestrator.tools.sql_tool import execute_readonly_sql

STATIC_DIR = Path(__file__).resolve().parent / "static"


# ---------------------------------------------------------------------------
# Request / Response Schemas
# ---------------------------------------------------------------------------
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
        description="Optional Python source code to grade inside the hardened 4-layer sandbox.",
    )
    test_code: str = Field(
        default="",
        max_length=5000,
        description="Optional assert-based test cases (AST-audited before sandbox execution).",
    )
    simulate_strict_judge: bool = Field(
        default=False,
        description="Enable multi-pass Evaluator-Optimizer refinement (capped at 3 iterations).",
    )
    session_id: str = Field(
        default="default",
        min_length=1,
        max_length=64,
        description="Session suffix combined with learner_id to form the thread_id.",
    )
    use_llm: bool = Field(
        default=True,
        description="Use Groq Live LLM when configured (True), or force zero-cost local mode (False).",
    )


class ChatResponse(BaseModel):
    """Structured multi-agent execution response with full observability & token trace."""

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
    token_usage: dict[str, Any] | None = None
    handoff_log: list[dict[str, Any]] = Field(default_factory=list)


class HITLResumeRequest(BaseModel):
    """Human advisor decision payload to resume a paused LangGraph HITL interrupt."""

    learner_id: str = Field(..., min_length=1, max_length=64)
    session_id: str = Field(default="default", min_length=1, max_length=64)
    decision: Literal["approved", "rejected", "modified"]
    advisor_name: str = Field(default="Mohamed Atef El-Sayed", min_length=1, max_length=120)
    advisor_notes: str = Field(default="", max_length=1000)
    override_employer: str | None = Field(default=None, max_length=200)


class LearnerCreateRequest(BaseModel):
    """Admin payload to create or update a learner record in SQLite."""

    learner_id: str = Field(..., min_length=3, max_length=32, pattern=r"^[A-Za-z0-9_-]+$")
    name: str = Field(..., min_length=2, max_length=120)
    bootcamp_track: Literal["Advanced Agentic AI", "Backend", "Data Science", "Frontend"]
    completed_modules: int = Field(..., ge=0, le=30)
    python_assignment_score: int = Field(..., ge=0, le=100)
    target_salary_egp: int = Field(..., ge=5000, le=250000)
    preferred_employers: str = Field(..., min_length=2, max_length=200)
    readiness_status: Literal["Ready for Placement", "In Progress", "Needs Review", "Dropped"]


class CurriculumUploadRequest(BaseModel):
    """Admin payload to add a new markdown/text curriculum document and auto-index it."""

    filename: str = Field(..., min_length=3, max_length=80)
    content: str = Field(..., min_length=20, max_length=50000)


class HealthResponse(BaseModel):
    """Service health and subsystem readiness payload."""

    status: Literal["ok"] = "ok"
    service: str = "talentflow-agentic-api"
    version: str = "3.0.0"
    vector_backend: str
    embedding_backend: str
    embedding_model: str
    checkpointer_backend: str
    indexed_chunks: int
    groq_enabled: bool
    auth_required: bool
    pending_hitl_count: int
    agents: list[str]


# ---------------------------------------------------------------------------
# App Singletons & Lifespan
# ---------------------------------------------------------------------------
_orchestrator: SprintsOrchestratorApp | None = None
_auth_store: AuthStore | None = None


def get_orchestrator() -> SprintsOrchestratorApp:
    """Return the initialized singleton SprintsOrchestratorApp."""
    global _orchestrator
    if _orchestrator is None:
        if not Path("data/sprints_learner_db.sqlite").exists():
            initialize_sqlite_db()
        _orchestrator = SprintsOrchestratorApp()
    return _orchestrator


def get_auth_store() -> AuthStore:
    """Return the initialized singleton AuthStore."""
    global _auth_store
    if _auth_store is None:
        orch = get_orchestrator()
        _auth_store = AuthStore(db_path=orch.config.platform_state_db_path)
    return _auth_store


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite DB, AuthStore, ChromaDB vector index, and LangGraph on startup."""
    initialize_sqlite_db()
    get_orchestrator()
    get_auth_store()
    yield


def _allowed_cors_origins() -> list[str]:
    raw = os.getenv("TALENTFLOW_ALLOWED_ORIGINS", "").strip()
    if raw:
        return [o.strip() for o in raw.split(",") if o.strip()]
    return [
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:7860",
        "http://127.0.0.1:7860",
    ]


app = FastAPI(
    title="TalentFlow Agentic AI Platform",
    description=(
        "Enterprise Multi-Agent AI Orchestrator powered by LangGraph, ChromaDB Semantic RAG, "
        "4-Layer Hardened Python Sandbox, Read-Only SQL Career Matcher, Persistent Checkpointing, "
        "JWT RBAC Governance, HITL Queue, and Token/Cost Telemetry."
    ),
    version="3.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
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
        token_usage=state.get("token_usage"),
        handoff_log=list(state.get("handoff_log") or []),
    )


# ---------------------------------------------------------------------------
# System & Authentication Endpoints
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> HTMLResponse:
    """Serve the built-in interactive multi-agent B2B console UI."""
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        return HTMLResponse(
            "<h1>TalentFlow Agentic AI API</h1><p>Visit <a href='/docs'>/docs</a> for Swagger UI.</p>"
        )
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health() -> HealthResponse:
    """Verify service readiness, vector/embedding engine, checkpointer backend, and HITL queue."""
    orch = get_orchestrator()
    pending = len(orch.session_store.list_hitl_queue("pending"))
    return HealthResponse(
        vector_backend=orch.vectorstore.backend_name,
        embedding_backend=orch.vectorstore.embedding_backend,
        embedding_model=orch.vectorstore.embedding_model,
        checkpointer_backend=orch.checkpointer_backend,
        indexed_chunks=orch.vectorstore.ensure_indexed(),
        groq_enabled=is_groq_enabled(),
        auth_required=is_auth_required(),
        pending_hitl_count=pending,
        agents=[
            "orchestrator_router",
            "advisor",
            "assessor_worker",
            "assessor_judge",
            "career_matcher",
            "hitl_review",
        ],
    )


@app.post("/auth/login", response_model=LoginResponse, tags=["Authentication"])
def login(req: LoginRequest) -> LoginResponse:
    """Authenticate a learner, advisor, or admin and return a signed HS256 JWT."""
    store = get_auth_store()
    user = store.authenticate(req.username, req.password)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = create_access_token(
        username=user.username,
        role=user.role,
        full_name=user.full_name,
        learner_id=user.learner_id,
    )
    return LoginResponse(access_token=token, user=user)


@app.get("/auth/me", response_model=AuthUser, tags=["Authentication"])
def auth_me(user: AuthUser = Depends(get_current_user)) -> AuthUser:
    """Return the currently authenticated user's profile and RBAC role."""
    return user


# ---------------------------------------------------------------------------
# Database & Curriculum Read Endpoints
# ---------------------------------------------------------------------------
@app.get("/learners", tags=["Database"])
def list_learners(user: AuthUser = Depends(get_current_user)) -> dict[str, Any]:
    """Return verified learner records from read-only SQLite (scoped for learner role)."""
    orch = get_orchestrator()
    if user.authenticated and user.role == "learner" and user.learner_id:
        res = execute_readonly_sql(
            "SELECT learner_id, name, bootcamp_track, completed_modules, "
            "python_assignment_score, target_salary_egp, preferred_employers, readiness_status "
            "FROM learners WHERE learner_id = ?",
            params=(user.learner_id,),
            db_path=orch.config.learner_db_path,
        )
    else:
        res = execute_readonly_sql(
            "SELECT learner_id, name, bootcamp_track, completed_modules, "
            "python_assignment_score, target_salary_egp, preferred_employers, readiness_status "
            "FROM learners ORDER BY learner_id LIMIT 100",
            db_path=orch.config.learner_db_path,
        )
    if not res["ok"]:
        raise HTTPException(status_code=503, detail=res["fallback"])
    return {"count": len(res["rows"]), "learners": res["rows"]}


@app.get("/partners", tags=["Database"])
def list_partners(_user: AuthUser = Depends(get_current_user)) -> dict[str, Any]:
    """Return Egyptian hiring partner openings from read-only SQLite."""
    orch = get_orchestrator()
    res = execute_readonly_sql(
        "SELECT opening_id, partner_name, role_title, track, min_python_score, "
        "min_salary_egp, max_salary_egp, location "
        "FROM hiring_partners ORDER BY partner_name, max_salary_egp DESC",
        db_path=orch.config.learner_db_path,
    )
    if not res["ok"]:
        raise HTTPException(status_code=503, detail=res["fallback"])
    return {"count": len(res["rows"]), "partners": res["rows"]}


@app.get("/curriculum", tags=["Curriculum"])
def list_curriculum(_user: AuthUser = Depends(get_current_user)) -> dict[str, Any]:
    """List indexed curriculum documents in the knowledge base."""
    orch = get_orchestrator()
    docs = []
    if orch.config.curriculum_dir.exists():
        for f in sorted(
            list(orch.config.curriculum_dir.glob("*.md"))
            + list(orch.config.curriculum_dir.glob("*.txt"))
        ):
            docs.append({"filename": f.name, "size_bytes": f.stat().st_size})
    return {
        "indexed_chunks": orch.vectorstore.ensure_indexed(),
        "embedding_backend": orch.vectorstore.embedding_backend,
        "embedding_model": orch.vectorstore.embedding_model,
        "documents": docs,
    }


# ---------------------------------------------------------------------------
# Core Multi-Agent Orchestrator & HITL Governance Endpoints
# ---------------------------------------------------------------------------
@app.post("/chat", response_model=ChatResponse, tags=["Orchestrator"])
def chat(
    req: ChatRequest,
    request: Request,
    response: Response,
    user: AuthUser = Depends(get_current_user),
) -> ChatResponse:
    """Run a single turn through the LangGraph multi-agent orchestrator."""
    enforce_rate_limit(request, response, identity=user.username if user.authenticated else None)

    # Learners authenticated via JWT are scoped to their own learner_id when assigned
    effective_learner_id = req.learner_id
    if user.authenticated and user.role == "learner" and user.learner_id and req.learner_id != user.learner_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Learner account '{user.username}' can only query own learner_id '{user.learner_id}'.",
        )

    orch = get_orchestrator()
    raw = orch.run_turn(
        learner_id=effective_learner_id,
        user_query=req.message,
        submitted_code=req.submitted_code,
        test_code=req.test_code,
        simulate_strict_judge=req.simulate_strict_judge,
        session_suffix=req.session_id,
        use_llm=req.use_llm,
    )
    return _build_chat_response(effective_learner_id, req.session_id, raw)


@app.get("/hitl/queue", tags=["Governance"])
def get_hitl_queue(
    status_filter: Literal["pending", "approved", "modified", "rejected", "all"] = Query(default="pending"),
    _user: AuthUser = Depends(require_roles("advisor", "admin")),
) -> dict[str, Any]:
    """Return pending or resolved Human-in-the-Loop referrals awaiting advisor sign-off."""
    orch = get_orchestrator()
    items = orch.session_store.list_hitl_queue(status_filter=status_filter)
    return {"status_filter": status_filter, "count": len(items), "items": items}


@app.post("/hitl/resume", response_model=ChatResponse, tags=["Governance"])
def resume_hitl(
    req: HITLResumeRequest,
    request: Request,
    response: Response,
    user: AuthUser = Depends(require_roles("advisor", "admin")),
) -> ChatResponse:
    """Resume a paused LangGraph HITL interrupt (Advisor / Admin role required)."""
    enforce_rate_limit(request, response, identity=user.username if user.authenticated else None)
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
    advisor_display = user.full_name if user.authenticated else req.advisor_name
    raw = orch.resume_hitl(
        learner_id=req.learner_id,
        decision=req.decision,
        advisor_name=advisor_display,
        advisor_notes=req.advisor_notes,
        override_employer=req.override_employer,
        session_suffix=req.session_id,
    )
    orch.session_store.record_audit(
        actor=user.username,
        role=user.role,
        action=f"hitl_{req.decision}",
        target=f"{req.learner_id}::{req.session_id}",
        details={"notes": req.advisor_notes, "override_employer": req.override_employer},
    )
    return _build_chat_response(req.learner_id, req.session_id, raw)


# ---------------------------------------------------------------------------
# Multi-Turn Session History, Reports & Observability
# ---------------------------------------------------------------------------
@app.get("/sessions", tags=["Sessions"])
def list_sessions(user: AuthUser = Depends(get_current_user)) -> dict[str, Any]:
    """List recent multi-turn sessions with turn counts and cumulative token usage."""
    orch = get_orchestrator()
    lid_filter = user.learner_id if (user.authenticated and user.role == "learner") else None
    sessions = orch.session_store.list_sessions(learner_id=lid_filter)
    return {"count": len(sessions), "sessions": sessions}


@app.get("/sessions/{thread_id}/history", tags=["Sessions"])
def session_history(
    thread_id: str,
    user: AuthUser = Depends(get_current_user),
) -> dict[str, Any]:
    """Return the full persisted multi-turn history for a specific thread_id."""
    if user.authenticated and user.role == "learner" and user.learner_id:
        if not thread_id.startswith(f"{user.learner_id}::"):
            raise HTTPException(status_code=403, detail="Cannot view another learner's session history.")
    orch = get_orchestrator()
    turns = orch.session_store.get_session_history(thread_id)
    return {"thread_id": thread_id, "count": len(turns), "turns": turns}


@app.get("/reports/{thread_id}", tags=["Reports"])
def export_session_report(
    thread_id: str,
    format: Literal["markdown", "html"] = Query(default="markdown"),
    user: AuthUser = Depends(get_current_user),
):
    """Export an audit-ready Markdown or print-ready HTML/PDF evaluation & placement report."""
    if user.authenticated and user.role == "learner" and user.learner_id:
        if not thread_id.startswith(f"{user.learner_id}::"):
            raise HTTPException(status_code=403, detail="Cannot export another learner's report.")
    orch = get_orchestrator()
    turns = orch.session_store.get_session_history(thread_id)
    if not turns:
        raise HTTPException(status_code=404, detail=f"No recorded session history found for '{thread_id}'.")
    hitl_all = orch.session_store.list_hitl_queue("all")
    hitl_item = next((h for h in hitl_all if h["thread_id"] == thread_id), None)
    safe_file = thread_id.replace("::", "_")

    if format == "html":
        html_doc = generate_html_report(thread_id=thread_id, turns=turns, hitl_item=hitl_item)
        return HTMLResponse(
            content=html_doc,
            headers={"Content-Disposition": f'inline; filename="talentflow_report_{safe_file}.html"'},
        )
    md_doc = generate_markdown_report(thread_id=thread_id, turns=turns, hitl_item=hitl_item)
    return PlainTextResponse(
        content=md_doc,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="talentflow_report_{safe_file}.md"'},
    )


@app.get("/metrics", tags=["Observability"])
def get_metrics(_user: AuthUser = Depends(get_current_user)) -> dict[str, Any]:
    """Return platform-wide token, estimated USD cost, latency, security, and HITL KPIs."""
    orch = get_orchestrator()
    return {
        "checkpointer_backend": orch.checkpointer_backend,
        "embedding_backend": orch.vectorstore.embedding_backend,
        "embedding_model": orch.vectorstore.embedding_model,
        **orch.session_store.get_metrics(),
    }


# ---------------------------------------------------------------------------
# Admin Data & Curriculum Management Endpoints (Admin Role Only)
# ---------------------------------------------------------------------------
@app.post("/admin/learners", status_code=201, tags=["Admin"])
def admin_upsert_learner(
    req: LearnerCreateRequest,
    user: AuthUser = Depends(require_roles("admin")),
) -> dict[str, Any]:
    """Create or update a learner record in sprints_learner_db.sqlite (Admin only)."""
    orch = get_orchestrator()
    with sqlite3.connect(orch.config.learner_db_path, timeout=5.0) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO learners (
                learner_id, name, bootcamp_track, completed_modules,
                python_assignment_score, target_salary_egp,
                preferred_employers, readiness_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                req.learner_id,
                req.name,
                req.bootcamp_track,
                req.completed_modules,
                req.python_assignment_score,
                req.target_salary_egp,
                req.preferred_employers,
                req.readiness_status,
            ),
        )
        conn.commit()
    orch.session_store.record_audit(
        actor=user.username,
        role=user.role,
        action="upsert_learner",
        target=req.learner_id,
        details=req.model_dump(),
    )
    return {"status": "saved", "learner": req.model_dump()}


@app.delete("/admin/learners/{learner_id}", tags=["Admin"])
def admin_delete_learner(
    learner_id: str,
    user: AuthUser = Depends(require_roles("admin")),
) -> dict[str, Any]:
    """Remove a learner record from sprints_learner_db.sqlite (Admin only)."""
    orch = get_orchestrator()
    with sqlite3.connect(orch.config.learner_db_path, timeout=5.0) as conn:
        cur = conn.execute("DELETE FROM learners WHERE learner_id = ?", (learner_id,))
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail=f"Learner '{learner_id}' not found.")
    orch.session_store.record_audit(
        actor=user.username,
        role=user.role,
        action="delete_learner",
        target=learner_id,
    )
    return {"status": "deleted", "learner_id": learner_id}


@app.post("/admin/curriculum", status_code=201, tags=["Admin"])
def admin_upload_curriculum(
    req: CurriculumUploadRequest,
    user: AuthUser = Depends(require_roles("admin")),
) -> dict[str, Any]:
    """Upload a new curriculum markdown/text file and index it immediately into ChromaDB."""
    orch = get_orchestrator()
    chunks_added = orch.vectorstore.ingest_document_text(req.filename, req.content)
    orch.session_store.record_audit(
        actor=user.username,
        role=user.role,
        action="upload_curriculum",
        target=req.filename,
        details={"chunks_added": chunks_added},
    )
    return {
        "status": "indexed",
        "filename": req.filename,
        "chunks_added": chunks_added,
        "total_indexed_chunks": orch.vectorstore.ensure_indexed(),
    }
